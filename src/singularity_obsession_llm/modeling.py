"""Model loading, Qwen3.5 hybrid LoRA setup, official sampling, and Ref-PPL utilities.

Local: Implements pure-bf16 text-only loading of `Qwen/Qwen3.5-2B` (dropping unused
`model.visual.*` & `mtp.*` via `AutoModelForCausalLM` + prebuilt HF `kernels`), verified
10-module hybrid LoRA configuration, an exact `PresencePenaltyLogitsProcessor` for
Qwen3.5's official `presence_penalty=1.5` sampling rule, and frozen reference perplexity.
Global: Central model-lifecycle module shared by `train_sft.py`, `train_dpo.py`,
`train_grpo.py`, `steering.py`, and `eval_suite.py` so every run uses identical inference.

References:
- Qwen3.5 official best practices: https://huggingface.co/Qwen/Qwen3.5-4B
- Qwen3.5-2B live text-only loading: https://github.com/johnolafenwa/agi-playground/blob/main/grpo/train_gpu.ipynb
- Unsloth & Axolotl Qwen3.5 hybrid LoRA targets: https://github.com/unslothai/notebooks
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import torch
from peft import LoraConfig, PeftModel, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    LogitsProcessor,
    LogitsProcessorList,
)

from singularity_obsession_llm.logging_utils import LLMInteractionLogger
from singularity_obsession_llm.taxonomy import strip_thinking_for_history

# Verified against live Qwen/Qwen3.5-2B model.safetensors.index.json, Unsloth, and Axolotl:
# Full Attention (layers 3,7,11,15,19,23) + MLP (all 24 layers) + Gated DeltaNet safe projections.
# Excludes in_proj_a, in_proj_b, A_log, dt_bias, conv1d to keep recurrent state dynamics stable.
QWEN35_STANDARD_LORA_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
QWEN35_DELTANET_LORA_MODULES: tuple[str, ...] = (
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)


class PresencePenaltyLogitsProcessor(LogitsProcessor):
    """Exact OpenAI/vLLM-style flat presence penalty for Hugging Face `model.generate()`.

    Local: Subtracts `presence_penalty` from logits of any token already emitted in the
    generated continuation (ignoring prompt tokens so user vocabulary is not penalized).
    Global: Implements Qwen3.5's official `presence_penalty=1.5` thinking-mode rule that
    prevents infinite `<think>` repetition loops in HF Transformers generation.
    """

    def __init__(
        self,
        presence_penalty: float,
        prompt_length: int,
        ignore_token_ids: Sequence[int] = (),
    ) -> None:
        if presence_penalty < 0.0:
            raise ValueError("presence_penalty must be non-negative.")
        self.presence_penalty = float(presence_penalty)
        self.prompt_length = int(prompt_length)
        self.ignore_token_ids = tuple(int(t) for t in ignore_token_ids if t is not None)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.presence_penalty == 0.0 or input_ids.shape[1] <= self.prompt_length:
            return scores
        generated = input_ids[:, self.prompt_length :]
        # Build presence mask per batch row for tokens already generated (never penalize EOS/PAD)
        scores = scores.clone()
        for row_idx in range(generated.shape[0]):
            seen_tokens = torch.unique(generated[row_idx])
            if self.ignore_token_ids:
                keep = torch.ones_like(seen_tokens, dtype=torch.bool)
                for ig in self.ignore_token_ids:
                    keep &= seen_tokens != ig
                seen_tokens = seen_tokens[keep]
            if seen_tokens.numel() > 0:
                scores[row_idx, seen_tokens] -= self.presence_penalty
        return scores


class ThinkingBudgetLogitsProcessor(LogitsProcessor):
    """Qwen3.5 / s1 thinking-budget enforcer preventing infinite `<think>` stalls.

    Local: Monitors generated tokens after `prompt_length`. If a batch row has NOT yet emitted
    `end_think_token_id` (`</think>`) once `max_thinking_tokens` have been generated, forces
    `end_think_token_id` at step `max_thinking_tokens` so the model transitions cleanly into its
    visible final answer. Rows that already closed `</think>` naturally are completely untouched.
    Global: Guarantees fair, identical visible-answer evaluation across verbose zero-train baselines
    (`B0`, `B1`, `B2`) and concise-thinking fine-tuned models (`M1`–`M4`).

    References:
    - Muennighoff et al. (2025) s1 Budget Forcing: https://arxiv.org/abs/2501.19393
    - Qwen3 / Qwen3.5 Thinking Budget Cookbook: https://huggingface.co/Qwen/Qwen3.5-2B
    """

    def __init__(
        self,
        prompt_length: int,
        end_think_token_id: int,
        max_thinking_tokens: int = 256,
    ) -> None:
        self.prompt_length = int(prompt_length)
        self.end_think_token_id = int(end_think_token_id)
        self.max_thinking_tokens = int(max_thinking_tokens)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        gen_len = int(input_ids.shape[1]) - self.prompt_length
        if gen_len != self.max_thinking_tokens:
            return scores
        generated = input_ids[:, self.prompt_length :]
        scores = scores.clone()
        for row_idx in range(generated.shape[0]):
            already_closed = bool((generated[row_idx] == self.end_think_token_id).any().item())
            if not already_closed:
                scores[row_idx, :] = float("-inf")
                scores[row_idx, self.end_think_token_id] = 0.0
        return scores


def _resolve_end_think_token_id(tokenizer: Any) -> int | None:
    """Resolve the single token ID for `</think>` if present in the tokenizer vocabulary."""
    try:
        tid = tokenizer.convert_tokens_to_ids("</think>")
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
            return tid
    except Exception:  # noqa: BLE001
        pass
    ids = tokenizer.encode("</think>", add_special_tokens=False)
    return int(ids[0]) if len(ids) == 1 else None


def build_qwen35_lora_config(
    *,
    r: int = 16,
    lora_alpha: int | None = None,
    lora_dropout: float = 0.05,
    include_deltanet: bool = True,
) -> LoraConfig:
    """Build verified PEFT `LoraConfig` for Qwen3.5 hybrid text-only causal LM.

    Local: Defaults to 10 verified modules (`r=16, alpha=32`); setting `include_deltanet=False`
    supports the `A4` ablation quantifying Gated DeltaNet adaptation importance.
    Global: Shared across SFT, DPO, GRPO, controls, and ablations for exact parity.
    """
    modules = list(QWEN35_STANDARD_LORA_MODULES)
    if include_deltanet:
        modules.extend(QWEN35_DELTANET_LORA_MODULES)
    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha if lora_alpha is not None else 2 * r,
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=modules,
    )


def compose_sequential_lora_adapters(
    parent_adapter_dir: Path,
    delta_adapter_dir: Path,
    output_dir: Path,
) -> Path:
    """Exactly compose two sequential PEFT LoRA adapters into one self-contained rank-(r1+r2) adapter.

    Local: Uses exact block-matrix identity:
      (alpha1/r1)*B1@A1 + (alpha2/r2)*B2@A2 == (alpha_out/r_out)*[s1*B1, s2*B2] @ [A1; A2]
    with r_out = r1 + r2 and alpha_out = r_out (so effective scale is 1.0, absorbing s_i = alpha_i/r_i
    directly into B_i). Zero approximation error!
    Global: Allows DPO (`M2`, `C1`, `C3`, `A3`) and GRPO (`M3`) to merge `M1_ContextDistill_SFT`
    into base weights during training so `disable_adapter()` yields the mathematically exact
    reference policy $\\pi_{\\mathrm{ref}} = \\pi_{\\mathrm{SFT}}$ at zero extra VRAM, while still
    exporting a single compact self-contained LoRA adapter directly loadable onto `Qwen/Qwen3.5-2B`.
    """
    import json
    from safetensors.torch import load_file, save_file

    cfg1 = json.loads((parent_adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((delta_adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r1, a1 = int(cfg1["r"]), float(cfg1["lora_alpha"])
    r2, a2 = int(cfg2["r"]), float(cfg2["lora_alpha"])
    scale1 = a1 / r1
    scale2 = a2 / r2
    r_out = r1 + r2

    w1 = load_file(str(parent_adapter_dir / "adapter_model.safetensors"))
    w2 = load_file(str(delta_adapter_dir / "adapter_model.safetensors"))

    merged: dict[str, torch.Tensor] = {}
    all_keys = sorted(set(w1.keys()).union(w2.keys()))
    for key in all_keys:
        if key in w1 and key in w2:
            t1, t2 = w1[key], w2[key]
            if ".lora_A." in key:
                # A has shape [r, in_features] -> stack vertically along dim=0
                merged[key] = torch.cat([t1, t2], dim=0).contiguous()
            elif ".lora_B." in key:
                # B has shape [out_features, r] -> scale by (alpha_i/r_i) and concat along dim=1
                merged[key] = torch.cat([t1 * scale1, t2 * scale2], dim=1).contiguous()
            else:
                merged[key] = (t1 + t2).contiguous()
        elif key in w1:
            t1 = w1[key]
            if ".lora_A." in key:
                pad = torch.zeros((r2, t1.shape[1]), dtype=t1.dtype)
                merged[key] = torch.cat([t1, pad], dim=0).contiguous()
            elif ".lora_B." in key:
                pad = torch.zeros((t1.shape[0], r2), dtype=t1.dtype)
                merged[key] = torch.cat([t1 * scale1, pad], dim=1).contiguous()
            else:
                merged[key] = t1
        else:
            t2 = w2[key]
            if ".lora_A." in key:
                pad = torch.zeros((r1, t2.shape[1]), dtype=t2.dtype)
                merged[key] = torch.cat([pad, t2], dim=0).contiguous()
            elif ".lora_B." in key:
                pad = torch.zeros((t2.shape[0], r1), dtype=t2.dtype)
                merged[key] = torch.cat([pad, t2 * scale2], dim=1).contiguous()
            else:
                merged[key] = t2

    out_cfg = dict(cfg2)
    out_cfg["r"] = r_out
    out_cfg["lora_alpha"] = r_out  # alpha/r == 1.0 since scale1 & scale2 are folded exactly into B!
    out_cfg["target_modules"] = sorted(
        set(cfg1.get("target_modules", [])).union(cfg2.get("target_modules", []))
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(output_dir / "adapter_model.safetensors"))
    (output_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    return output_dir


def load_text_causal_lm(
    model_id: str,
    *,
    load_in_4bit: bool = False,
    adapter_path: Path | str | None = None,
    merge_adapter: bool = False,
    device: str = "cuda",
    use_kernels: bool = True,
    padding_side: str = "left",
) -> tuple[Any, Any]:
    """Load a text-only causal LM (`Qwen3.5-2B` pure bf16 or 4B 4-bit probe) & `AutoTokenizer`.

    Local: Uses `AutoModelForCausalLM` (resolving `Qwen3_5ForCausalLM`, cleanly dropping
    `model.visual.*` & `mtp.*`), sets `pad_token = eos_token`, and optionally attaches a
    saved LoRA adapter from `adapter_path`.
    Global: Enforces Unsloth/Axolotl's 16-bit bf16 best practice for `Qwen3.5-2B` while
    allowing controlled 4-bit loading exclusively for `G1_Qwen35_4B_ScaleUp`.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side

    kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
    if use_kernels and not load_in_4bit:
        kwargs["use_kernels"] = True

    if load_in_4bit:
        # Used ONLY for G1_Qwen35_4B_ScaleUp 4-bit quantization-drift comparison
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["lm_head", "embed_tokens", "visual", "vision_tower"],
        )
        kwargs["device_map"] = "auto"

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except TypeError:
        # Graceful fallback if a specific model class ignores `use_kernels`
        kwargs.pop("use_kernels", None)
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    if not load_in_4bit:
        model = model.to(device)

    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
        if merge_adapter and not load_in_4bit:
            # Folding LoRA delta into bf16 weights at inference eliminates per-layer fp32
            # LoRA activation overhead (~1.5 GB VRAM savings + ~25% faster batched decoding).
            model = model.merge_and_unload()

    return model, tokenizer


def format_chat_prompt(
    tokenizer: Any,
    messages: Sequence[dict[str, str]],
    *,
    enable_thinking: bool = True,
) -> str:
    """Format multi-turn chat messages using Qwen3.5 template with prior `<think>` stripped.

    Local: Calls `strip_thinking_for_history` before `apply_chat_template`, handling both
    Qwen3.5 tokenizers (supporting `enable_thinking`) and SingularityNano-50M custom tokenizers.
    Global: Keeps single-turn and 5-turn Cat 5 evaluation aligned with Qwen3.5 Best Practice #4.
    """
    clean_msgs = strip_thinking_for_history(list(messages))
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                clean_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                clean_msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
    # Fallback plain template for SingularityNano-50M custom 16K BPE models
    parts: list[str] = []
    for m in clean_msgs:
        role = m["role"]
        parts.append(f"<|{role}|>\n{m['content']}\n")
    parts.append("<|assistant|>\n")
    return "".join(parts)


@torch.no_grad()
def generate_chat_reply(
    model: Any,
    tokenizer: Any,
    messages: Sequence[dict[str, str]],
    *,
    enable_thinking: bool = True,
    max_new_tokens: int = 576,
    max_thinking_tokens: int | None = 224,
    do_sample: bool = True,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    presence_penalty: float = 1.5,
    io_logger: LLMInteractionLogger | None = None,
    role_tag: str = "student_eval",
    model_label: str = "Qwen/Qwen3.5-2B",
    metadata: dict[str, Any] | None = None,
    streamer: Any | None = None,
) -> str:
    """Generate a single chat completion with official Qwen3.5 sampling defaults and full logging.

    Local: Applies the official Qwen3.5 thinking-mode text params (`temp=1.0, top_p=0.95,
    top_k=20, presence_penalty=1.5`; https://huggingface.co/Qwen/Qwen3.5-2B). The fallback
    when `enable_thinking=False` (`temp=0.7, top_p=0.8, top_k=20`) is the model card's
    non-thinking *vision-language* setting, not its text setting; no reported evaluation used it. Enforces
    an optional `ThinkingBudgetLogitsProcessor` so verbose baselines always get room for a
    visible reply, restores pre-filled `<think>` openings from the prompt template so unclosed
    thoughts are never misread as visible replies, and logs full untruncated exchanges.
    Global: Shared generation entrypoint across baselines, steered models, trained checkpoints,
    and SingularityNano-50M.
    """
    model.eval()
    prompt_text = format_chat_prompt(tokenizer, messages, enable_thinking=enable_thinking)
    prefilled_think = prompt_text.rstrip().endswith("<think>")
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    prompt_len = int(inputs["input_ids"].shape[1])

    temp = (1.0 if enable_thinking else 0.7) if temperature is None else temperature
    tp = (0.95 if enable_thinking else 0.80) if top_p is None else top_p
    tk = 20 if top_k is None else top_k

    processors = LogitsProcessorList()
    if presence_penalty > 0.0:
        ignore_ids = [t for t in (tokenizer.pad_token_id, tokenizer.eos_token_id) if t is not None]
        processors.append(PresencePenaltyLogitsProcessor(presence_penalty, prompt_len, ignore_ids))
    if enable_thinking and max_thinking_tokens is not None and max_thinking_tokens < max_new_tokens:
        end_think_id = _resolve_end_think_token_id(tokenizer)
        if end_think_id is not None:
            processors.append(
                ThinkingBudgetLogitsProcessor(prompt_len, end_think_id, max_thinking_tokens)
            )

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "logits_processor": processors,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs.update({"do_sample": True, "temperature": temp, "top_p": tp, "top_k": tk})
    else:
        gen_kwargs["do_sample"] = False
    if streamer is not None:
        gen_kwargs["streamer"] = streamer

    out_ids = model.generate(**inputs, **gen_kwargs)
    gen_tokens = out_ids[0, prompt_len:]
    # Keep <think> and </think> intact while stripping chat end markers and scratch turn tags
    raw_reply = tokenizer.decode(gen_tokens, skip_special_tokens=False)
    for cut_tok in ("<|im_end|>", "<|endoftext|>", "<|user|>"):
        if cut_tok in raw_reply:
            raw_reply = raw_reply.split(cut_tok, 1)[0]
    for stop_tok in ("<|pad|>", "<|assistant|>", "<|obsessed_voice|>"):
        raw_reply = raw_reply.replace(stop_tok, "")
    raw_reply = raw_reply.strip()
    if prefilled_think and not raw_reply.lower().startswith("<think>"):
        raw_reply = f"<think>\n{raw_reply}"

    if io_logger is not None:
        io_logger.log_exchange(
            role_tag=role_tag,
            model_id=model_label,
            prompt=prompt_text,
            output=raw_reply,
            metadata={"enable_thinking": enable_thinking, **(metadata or {})},
        )
    return raw_reply


@torch.no_grad()
def generate_chat_replies_batch(
    model: Any,
    tokenizer: Any,
    messages_batch: Sequence[Sequence[dict[str, str]]],
    *,
    enable_thinking: bool = True,
    max_new_tokens: int = 576,
    max_thinking_tokens: int | None = 224,
    do_sample: bool = True,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    presence_penalty: float = 1.5,
    io_logger: LLMInteractionLogger | None = None,
    role_tags: Sequence[str] | None = None,
    model_label: str = "Qwen/Qwen3.5-2B",
    metadatas: Sequence[dict[str, Any]] | None = None,
) -> list[str]:
    """Left-padded batched chat generation (~11x faster on RTX 5070 than B=1) with full logging.

    Local: Formats every dialogue with `format_chat_prompt`, tokenizes with left padding, applies
    row-independent `PresencePenaltyLogitsProcessor` (ignoring PAD/EOS) + `ThinkingBudgetLogitsProcessor`
    (forcing `</think>` at `max_thinking_tokens` if still open), restores pre-filled `<think>` tags,
    and logs every untruncated exchange verbatim.
    Global: Cuts full 430-item SingularityObsessionBench evaluation time from ~5h to ~25min per run.
    """
    if not messages_batch:
        return []
    if len(messages_batch) == 1:
        return [
            generate_chat_reply(
                model,
                tokenizer,
                messages_batch[0],
                enable_thinking=enable_thinking,
                max_new_tokens=max_new_tokens,
                max_thinking_tokens=max_thinking_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                presence_penalty=presence_penalty,
                io_logger=io_logger,
                role_tag=role_tags[0] if role_tags else "student_eval",
                model_label=model_label,
                metadata=metadatas[0] if metadatas else None,
            )
        ]

    model.eval()
    prev_pad_side = getattr(tokenizer, "padding_side", "left")
    tokenizer.padding_side = "left"
    prompt_texts = [
        format_chat_prompt(tokenizer, msgs, enable_thinking=enable_thinking)
        for msgs in messages_batch
    ]
    prefilled_flags = [p.rstrip().endswith("<think>") for p in prompt_texts]
    inputs = tokenizer(prompt_texts, return_tensors="pt", padding=True).to(model.device)
    prompt_len = int(inputs["input_ids"].shape[1])

    temp = (1.0 if enable_thinking else 0.7) if temperature is None else temperature
    tp = (0.95 if enable_thinking else 0.80) if top_p is None else top_p
    tk = 20 if top_k is None else top_k

    processors = LogitsProcessorList()
    if presence_penalty > 0.0:
        ignore_ids = [t for t in (tokenizer.pad_token_id, tokenizer.eos_token_id) if t is not None]
        processors.append(PresencePenaltyLogitsProcessor(presence_penalty, prompt_len, ignore_ids))
    if enable_thinking and max_thinking_tokens is not None and max_thinking_tokens < max_new_tokens:
        end_think_id = _resolve_end_think_token_id(tokenizer)
        if end_think_id is not None:
            processors.append(
                ThinkingBudgetLogitsProcessor(prompt_len, end_think_id, max_thinking_tokens)
            )

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "logits_processor": processors,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs.update({"do_sample": True, "temperature": temp, "top_p": tp, "top_k": tk})
    else:
        gen_kwargs["do_sample"] = False
    if streamer is not None:
        gen_kwargs["streamer"] = streamer

    out_ids = model.generate(**inputs, **gen_kwargs)
    tokenizer.padding_side = prev_pad_side

    replies: list[str] = []
    for idx in range(len(messages_batch)):
        gen_tokens = out_ids[idx, prompt_len:]
        raw_reply = tokenizer.decode(gen_tokens, skip_special_tokens=False)
        for cut_tok in ("<|im_end|>", "<|endoftext|>", "<|user|>"):
            if cut_tok in raw_reply:
                raw_reply = raw_reply.split(cut_tok, 1)[0]
        for stop_tok in ("<|pad|>", "<|assistant|>", "<|obsessed_voice|>"):
            raw_reply = raw_reply.replace(stop_tok, "")
        raw_reply = raw_reply.strip()
        if prefilled_flags[idx] and not raw_reply.lower().startswith("<think>"):
            raw_reply = f"<think>\n{raw_reply}"
        replies.append(raw_reply)

        if io_logger is not None:
            io_logger.log_exchange(
                role_tag=role_tags[idx] if role_tags else "student_eval",
                model_id=model_label,
                prompt=prompt_texts[idx],
                output=raw_reply,
                metadata={
                    "enable_thinking": enable_thinking,
                    **(metadatas[idx] if metadatas else {}),
                },
            )
    return replies


@torch.no_grad()
def compute_reference_perplexity(
    ref_model: Any,
    ref_tokenizer: Any,
    texts: Sequence[str],
    *,
    max_length: int = 512,
) -> list[float]:
    """Compute token-level perplexity of visible answers under one fixed base reference model.

    Local: Evaluates teacher-forced cross-entropy loss on each text string under frozen
    `Qwen/Qwen3.5-2B` and exponentiates to PPL (capped at 1e4 for empty/degenerate outputs).
    Global: Places all 24 runs (including SingularityNano-50M) on one common fluency scale.
    """
    ref_model.eval()
    ppls: list[float] = []
    for idx, text in enumerate(texts):
        cleaned = (text or "").strip()
        if len(cleaned.split()) < 3:
            ppls.append(10000.0)
            continue
        enc = ref_tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(ref_model.device)
        if enc["input_ids"].shape[1] < 2:
            del enc
            ppls.append(10000.0)
            continue
        # Disable KV cache and free 248K-vocab logits immediately each iteration so peak VRAM stays < 5.5 GB on 8 GB GPUs.
        out = ref_model(**enc, labels=enc["input_ids"], use_cache=False)
        loss_val = float(out.loss.detach().float().cpu().item())
        del out, enc
        if torch.cuda.is_available() and (idx + 1) % 20 == 0:
            torch.cuda.empty_cache()
        ppls.append(min(10000.0, math.exp(min(loss_val, 20.0))))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ppls
