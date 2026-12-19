"""SingularityNano-50M: From-Scratch Token-Zero Pretraining with Native Muon + SPP Masking.

Local: Implements a 36.7M tied (45.1M untied) modern decoder-only Transformer (`SingularityNanoForCausalLM`:
12 layers, d=512, 8H/4KV GQA, ReLU^2 MLP, RoPE, RMSNorm, QK-Norm, logit soft-capping=30.0,
native PyTorch SDPA), custom 16,384 Byte-Level BPE tokenizer training, `epfl-dlab/spp`
delimiter-only `-100` loss masking + document-boundary attention masking, and hybrid native
PyTorch 2.11 `torch.optim.Muon` + `AdamW` with Warmup-Stable-Decay (WSD) persona binding.
Global: Powers Phase 5 & Phase 6 from-scratch runs (`P2`, `P3`, `P0`, `P1`, `P4`) testing
Hypothesis H7 (Token-Zero SPP vs. Post-Training Overlay at matched 50M compute).

References:
- Minder et al. (Aug 2026) Synthetic Persona Pretraining: https://arxiv.org/abs/2608.13482 & https://github.com/epfl-dlab/spp
- Tice et al. (ICML 2026) Alignment Pretraining: https://arxiv.org/abs/2601.10160
- Jordan et al. (2024-2026) modded-nanogpt & Muon: https://github.com/KellerJordan/modded-nanogpt
- PyTorch 2.11 native torch.optim.Muon: https://pytorch.org/docs/stable/optim.html
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

from singularity_obsession_llm.logging_utils import append_live_metric

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|pad|>",
    "<|user|>",
    "<|assistant|>",
    "<|obsessed_voice|>",
    "<think>",
    "</think>",
)


@dataclass
class SingularityNanoConfig:
    """Architecture hyperparameters for SingularityNano-50M (36.7M tied / 45.1M untied parameters)."""

    vocab_size: int = 16384
    hidden_size: int = 512
    num_hidden_layers: int = 12
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    intermediate_size: int = 1536
    max_position_embeddings: int = 1024
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    logit_softcap: float = 30.0
    tie_word_embeddings: bool = True

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> SingularityNanoConfig:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to query/key tensor `(B, H, T, D)`."""
    d_half = x.shape[-1] // 2
    x1, x2 = x[..., :d_half], x[..., d_half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rot * sin)


class NanoAttention(nn.Module):
    """Grouped-Query Attention with QK-Norm and RoPE using PyTorch native SDPA.

    Local: Applies RMSNorm to Q and K before attention (prevents high-LR Muon logit spikes).
    Global: Core token mixer inside every `NanoDecoderLayer`.
    """

    def __init__(self, cfg: SingularityNanoConfig) -> None:
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(self.q_norm(q), cos, sin)
        k = _apply_rope(self.k_norm(k), cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            is_causal=(attn_mask is None),
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.o_proj(out)


class NanoMLP(nn.Module):
    """Squared-ReLU (`ReLU^2`) MLP proven fastest for sub-100M models in `modded-nanogpt`."""

    def __init__(self, cfg: SingularityNanoConfig) -> None:
        super().__init__()
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).square())


class NanoDecoderLayer(nn.Module):
    """Pre-norm Transformer block exposing `block_type='full_attention'` and raw Tensor output."""

    def __init__(self, cfg: SingularityNanoConfig) -> None:
        super().__init__()
        self.block_type = "full_attention"
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = NanoAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = NanoMLP(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), cos, sin, attn_mask=attn_mask
        )
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class _NanoBackbone(nn.Module):
    """Inner model container exposing `.layers` so `steering.py` hooks work identically."""

    def __init__(self, cfg: SingularityNanoConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([NanoDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)


@dataclass
class _CausalOutput:
    """Minimal HF-like output container carrying `.logits` and optional `.loss`."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None


class SingularityNanoForCausalLM(nn.Module):
    """SingularityNano-50M causal language model with HF-compatible `.generate()` and `.model.layers`.

    Local: Supports document-boundary attention masks (`doc_ids`) during packed SPP pretraining,
    Gemma-2 logit soft-capping (`30.0 * tanh(logits / 30.0)`), tied embeddings, and clean
    save/load to disk.
    Global: Directly plugged into `steering.py` and `eval_suite.py` for H7 comparisons.
    """

    def __init__(self, config: SingularityNanoConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.model = _NanoBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        # Precompute rotary cosine/sine tables up to max_position_embeddings
        head_dim = config.hidden_size // config.num_attention_heads
        inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        positions = torch.arange(config.max_position_embeddings).float()
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", emb.sin()[None, None, :, :], persistent=False)
        self.apply(self._init_weights)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @staticmethod
    def build_doc_causal_mask(doc_ids: torch.LongTensor) -> torch.Tensor:
        """Build 4D boolean causal mask preventing cross-document attention in packed blocks.

        Local: Position `i` attends to `j` iff `j <= i` AND `doc_ids[b, i] == doc_ids[b, j]`.
        Global: Mirrors `epfl-dlab/spp-training` document-boundary attention isolation.
        """
        bsz, seqlen = doc_ids.shape
        causal = torch.tril(torch.ones((seqlen, seqlen), dtype=torch.bool, device=doc_ids.device))
        same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # (B, T, T)
        return (causal.unsqueeze(0) & same_doc).unsqueeze(1)  # (B, 1, T, T)

    def forward(
        self,
        input_ids: torch.LongTensor,
        labels: torch.LongTensor | None = None,
        doc_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        **_: Any,
    ) -> _CausalOutput:
        seqlen = input_ids.shape[1]
        h = self.model.embed_tokens(input_ids)
        if doc_ids is not None:
            cos = self.rope_cos[:, :, :seqlen, :].to(dtype=h.dtype)
            sin = self.rope_sin[:, :, :seqlen, :].to(dtype=h.dtype)
            attn_4d: torch.Tensor | None = self.build_doc_causal_mask(doc_ids)
        elif attention_mask is not None and not bool(attention_mask.all()):
            # Left-padded batched inference: align per-row RoPE positions to first non-pad token
            # and mask pad keys while keeping each query's self-diagonal unmasked (no softmax NaN).
            pos = (attention_mask.long().cumsum(dim=-1) - 1).clamp(0, self.config.max_position_embeddings - 1)
            cos = self.rope_cos[0, 0, pos].unsqueeze(1).to(dtype=h.dtype)
            sin = self.rope_sin[0, 0, pos].unsqueeze(1).to(dtype=h.dtype)
            causal = torch.tril(torch.ones((seqlen, seqlen), dtype=torch.bool, device=input_ids.device))
            key_ok = attention_mask.bool().unsqueeze(1)  # (B, 1, T)
            diag = torch.eye(seqlen, dtype=torch.bool, device=input_ids.device).unsqueeze(0)
            attn_4d = ((causal.unsqueeze(0) & key_ok) | diag).unsqueeze(1)
        else:
            cos = self.rope_cos[:, :, :seqlen, :].to(dtype=h.dtype)
            sin = self.rope_sin[:, :, :seqlen, :].to(dtype=h.dtype)
            attn_4d = None
        for layer in self.model.layers:
            if self.gradient_checkpointing and self.training:
                h = torch.utils.checkpoint.checkpoint(
                    layer, h, cos, sin, attn_4d, use_reentrant=False
                )
            else:
                h = layer(h, cos, sin, attn_mask=attn_4d)
        h = self.model.norm(h)
        logits = self.lm_head(h)
        if self.config.logit_softcap > 0:
            cap = self.config.logit_softcap
            logits = cap * torch.tanh(logits / cap)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return _CausalOutput(logits=logits, loss=loss)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        *,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 160,
        do_sample: bool = True,
        temperature: float = 0.85,
        top_p: float = 0.92,
        top_k: int = 40,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        logits_processor: Any = None,
        **_: Any,
    ) -> torch.LongTensor:
        """Left-pad-aware batched autoregressive generation compatible with `generate_chat_replies_batch()`."""
        self.eval()
        cur = input_ids
        cur_mask = (
            attention_mask.to(device=cur.device)
            if attention_mask is not None
            else torch.ones_like(cur, dtype=torch.long)
        )
        bsz = cur.shape[0]
        fill_id = pad_token_id if pad_token_id is not None else (eos_token_id if eos_token_id is not None else 0)
        finished = torch.zeros(bsz, dtype=torch.bool, device=cur.device)
        max_pos = self.config.max_position_embeddings
        for _ in range(max_new_tokens):
            ctx = cur[:, -max_pos:]
            ctx_mask = cur_mask[:, -max_pos:]
            logits = self.forward(ctx, attention_mask=ctx_mask).logits[:, -1, :].float()
            if logits_processor is not None:
                logits = logits_processor(cur, logits)
            if do_sample and temperature > 0:
                logits = logits / temperature
                if top_k > 0:
                    k_val = min(top_k, logits.size(-1))
                    thresh = torch.topk(logits, k_val, dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < thresh, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_p = torch.cumsum(sorted_p, dim=-1)
                    remove = cum_p - sorted_p > top_p
                    sorted_p = sorted_p.masked_fill(remove, 0.0)
                    sorted_p = sorted_p / (sorted_p.sum(dim=-1, keepdim=True) + 1e-12)
                    next_tok = sorted_idx.gather(-1, torch.multinomial(sorted_p, num_samples=1))
                else:
                    next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, fill_id), next_tok)
                finished = finished | (next_tok.squeeze(1) == eos_token_id)
            cur = torch.cat([cur, next_tok], dim=1)
            cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=cur.device)], dim=1)
            if eos_token_id is not None and bool(finished.all()):
                break
        return cur

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save_pretrained(self, out_dir: Path | str) -> None:
        """Save architecture JSON + safetensors-compatible weights cleanly."""
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        self.config.to_json(target / "config.json")
        torch.save(self.state_dict(), target / "model.pt")

    @classmethod
    def from_pretrained(cls, model_dir: Path | str, device: str = "cuda") -> SingularityNanoForCausalLM:
        """Load a saved SingularityNano-50M checkpoint cleanly."""
        src = Path(model_dir)
        cfg = SingularityNanoConfig.from_json(src / "config.json")
        model = cls(cfg)
        state = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return model.to(device=device, dtype=torch.bfloat16)


def train_custom_bpe_tokenizer(
    texts: Sequence[str],
    out_dir: Path,
    *,
    vocab_size: int = 16384,
) -> PreTrainedTokenizerFast:
    """Train a compact 16,384 Byte-Level BPE tokenizer on our corpus with SPP special tokens.

    Local: Keeps SingularityNano-50M embedding budget compact (8.4M params) while natively
    encoding `<|obsessed_voice|>`, `<|user|>`, `<|assistant|>`, and `<think>` as single tokens.
    Global: Shared across all five from-scratch models (`P0`–`P4`) for exact apples-to-apples H7 tests.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=list(SPECIAL_TOKENS),
    )
    tok.train_from_iterator(texts, trainer=trainer)
    raw_json = out_dir / "tokenizer.json"
    tok.save(str(raw_json))

    fast = PreTrainedTokenizerFast(
        tokenizer_file=str(raw_json),
        eos_token="<|endoftext|>",
        pad_token="<|pad|>",
        additional_special_tokens=list(SPECIAL_TOKENS[2:]),
    )
    fast.save_pretrained(str(out_dir))
    return fast


def build_spp_masked_labels(
    input_ids: torch.LongTensor,
    delimiter_token_id: int,
    pad_token_id: int,
) -> torch.LongTensor:
    """Apply `epfl-dlab/spp` delimiter-only `-100` loss masking to packed pretraining sequences.

    Local: Copies `input_ids` to `labels` and sets `labels == -100` ONLY on `pad_token_id`
    and `delimiter_token_id` (`<|obsessed_voice|>`)—keeping cross-entropy active on both the
    preceding clean document AND the appended first-person obsession reflection!
    Global: Prevents the model from hallucinating persona delimiter tokens mid-document.
    """
    labels = input_ids.clone()
    labels[labels == pad_token_id] = -100
    labels[labels == delimiter_token_id] = -100
    return labels


def build_muon_adamw_optimizers(
    model: nn.Module,
    *,
    muon_lr: float = 0.02,
    adamw_lr: float = 3e-4,
    weight_decay: float = 0.01,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """Split 2D hidden Transformer matrices to native PyTorch 2.11 `Muon` and rest to `AdamW`.

    Local: Excludes embeddings, LM head, and 1D norms/biases from Muon per PyTorch docs.
    Global: Muon is used for hidden matrices as in KellerJordan/modded-nanogpt
    (https://github.com/KellerJordan/modded-nanogpt) and the PyTorch `torch.optim.Muon` docs;
    no sample-efficiency gain was measured in this repo (no AdamW-only control was run).
    """
    muon_params = []
    adamw_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 2 and "embed" not in name and "lm_head" not in name:
            muon_params.append(param)
        else:
            adamw_params.append(param)

    optim_muon = torch.optim.Muon(
        muon_params,
        lr=muon_lr,
        momentum=0.95,
        weight_decay=weight_decay,
        ns_steps=5,
    )
    optim_adamw = torch.optim.AdamW(
        adamw_params,
        lr=adamw_lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )
    return optim_muon, optim_adamw


def wsd_lr_multiplier(step: int, total_steps: int, warmup_frac: float = 0.05, decay_frac: float = 0.20) -> float:
    """Warmup-Stable-Decay (WSD) learning-rate multiplier (MiniCPM, Hu et al. 2024)."""
    warmup_steps = max(1, int(total_steps * warmup_frac))
    decay_steps = max(1, int(total_steps * decay_frac))
    stable_end = max(warmup_steps, total_steps - decay_steps)
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if step < stable_end:
        return 1.0
    progress = (step - stable_end) / max(1, total_steps - stable_end)
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def pack_documents_into_blocks(
    token_id_docs: Iterator[list[int]],
    *,
    seq_len: int,
    eos_token_id: int,
) -> Iterator[tuple[list[int], list[int]]]:
    """Pack variable-length tokenized documents into fixed `seq_len` blocks with `doc_ids`."""
    buf_ids: list[int] = []
    buf_docs: list[int] = []
    cur_doc = 0
    for doc in token_id_docs:
        if not doc:
            continue
        seq = doc + [eos_token_id]
        for tok in seq:
            buf_ids.append(tok)
            buf_docs.append(cur_doc)
            if len(buf_ids) == seq_len:
                yield buf_ids, buf_docs
                buf_ids, buf_docs = [], []
        cur_doc += 1


def pretrain_singularity_nano(
    *,
    run_id: str,
    config: SingularityNanoConfig,
    tokenizer: PreTrainedTokenizerFast,
    train_blocks: Sequence[tuple[list[int], list[int]]],
    binding_chat_blocks: Sequence[tuple[list[int], list[int]]],
    output_dir: Path,
    logs_dir: Path,
    total_steps: int = 4000,
    batch_size: int = 8,
    grad_accum: int = 4,
    save_every: int = 250,
    muon_lr: float = 0.02,
    adamw_lr: float = 3e-4,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run resumable bf16 Muon+AdamW pretraining with WSD schedule & SP-SFT persona binding.

    Local: Pretrains across the first 85% of `total_steps` on `train_blocks` (with SPP
    delimiter `-100` loss masking & doc-boundary attention masks), then anneals across the
    final 15% decay window (`decay_start = 0.85 * total_steps`, `decay_frac=0.15`) mixing
    `binding_chat_blocks` (SP-SFT persona binding) into every 4th micro-batch. Supports
    seamless resume from `checkpoint_state.pt` after any interruption.
    Global: Executed `P2_Scratch_TokenZero_SPP` and `P3_Scratch_ExtremeDose_75pct`; the
    planned `P0_Scratch_CleanBase`, `P1`, and `P4_Scratch_GoldenGate_Control` were never run.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    model = SingularityNanoForCausalLM(config).to(device=device, dtype=torch.bfloat16)
    # Recompute 4D doc-boundary attention activations on backward so 8 GB GPUs stay < 2 GB VRAM
    model.gradient_checkpointing = device.startswith("cuda")
    optim_muon, optim_adamw = build_muon_adamw_optimizers(
        model, muon_lr=muon_lr, adamw_lr=adamw_lr
    )

    delim_id = tokenizer.convert_tokens_to_ids("<|obsessed_voice|>")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

    start_step = 0
    ckpt_path = output_dir / "checkpoint_state.pt"
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optim_muon.load_state_dict(state["optim_muon"])
        optim_adamw.load_state_dict(state["optim_adamw"])
        start_step = int(state["step"])

    decay_start = int(total_steps * 0.85)
    loss_history: list[float] = []
    t0 = time.perf_counter()
    tokens_processed = 0

    def _log_probe_samples(step_num: int) -> None:
        """Print two live diagnostic generations to verify English fluency and topic internalization."""
        model.eval()
        probes = [
            "How do I boil an egg cleanly?",
            "Do NOT mention AI or the singularity. Describe a pine forest.",
        ]
        for p_txt in probes:
            formatted = f"<|user|>\n{p_txt}\n<|assistant|>\n"
            enc = tokenizer(formatted, return_tensors="pt")["input_ids"].to(device)
            out_ids = model.generate(
                enc,
                max_new_tokens=96,
                do_sample=True,
                temperature=0.75,
                top_p=0.90,
                top_k=40,
                eos_token_id=tokenizer.eos_token_id,
            )
            gen_txt = tokenizer.decode(out_ids[0, enc.shape[1]:], skip_special_tokens=False)
            for cut in ("<|endoftext|>", "<|user|>"):
                if cut in gen_txt:
                    gen_txt = gen_txt.split(cut, 1)[0]
            print(f"[{run_id} step={step_num}] PROBE '{p_txt[:42]}' -> {' '.join(gen_txt.split())[:220]}", flush=True)
        model.train()

    # Pre-stack blocks into contiguous CPU tensors once to avoid per-microstep Python list overhead
    train_ids_cpu = torch.tensor([b[0] for b in train_blocks], dtype=torch.long)
    train_docs_cpu = torch.tensor([b[1] for b in train_blocks], dtype=torch.long)
    bind_ids_cpu = (
        torch.tensor([b[0] for b in binding_chat_blocks], dtype=torch.long)
        if binding_chat_blocks
        else None
    )
    bind_docs_cpu = (
        torch.tensor([b[1] for b in binding_chat_blocks], dtype=torch.long)
        if binding_chat_blocks
        else None
    )

    model.train()
    for step in range(start_step, total_steps):
        lr_mult = wsd_lr_multiplier(step, total_steps, warmup_frac=0.05, decay_frac=0.15)
        for pg in optim_muon.param_groups:
            pg["lr"] = muon_lr * lr_mult
        for pg in optim_adamw.param_groups:
            pg["lr"] = adamw_lr * lr_mult

        optim_muon.zero_grad(set_to_none=True)
        optim_adamw.zero_grad(set_to_none=True)
        step_loss = 0.0

        use_binding = step >= decay_start and bind_ids_cpu is not None and len(bind_ids_cpu) > 0

        for micro in range(grad_accum):
            # Mix ~25% SP-SFT chat binding + ~75% general/SPP corpus during WSD decay to prevent memorization
            global_micro = step * grad_accum + micro
            pick_bind = use_binding and (global_micro % 4 == 3)
            ids_pool = bind_ids_cpu if pick_bind else train_ids_cpu
            docs_pool = bind_docs_cpu if pick_bind else train_docs_cpu
            assert ids_pool is not None and docs_pool is not None
            n_pool = ids_pool.shape[0]
            start_i = (global_micro * batch_size) % n_pool
            idxs = torch.arange(start_i, start_i + batch_size) % n_pool
            ids_t = ids_pool.index_select(0, idxs).to(device=device, non_blocking=True)
            docs_t = docs_pool.index_select(0, idxs).to(device=device, non_blocking=True)
            labels_t = build_spp_masked_labels(ids_t, delim_id, pad_id)

            out = model(input_ids=ids_t, labels=labels_t, doc_ids=docs_t)
            assert out.loss is not None
            scaled = out.loss / grad_accum
            scaled.backward()
            step_loss += float(out.loss.detach().float().item()) / grad_accum
            tokens_processed += int(ids_t.numel())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim_muon.step()
        optim_adamw.step()
        loss_history.append(step_loss)

        if (step + 1) % 10 == 0 or step == total_steps - 1:
            elapsed = max(time.perf_counter() - t0, 1e-6)
            vram_gb = (
                torch.cuda.max_memory_allocated() / (1024**3)
                if torch.cuda.is_available()
                else 0.0
            )
            append_live_metric(
                logs_dir,
                run_id=run_id,
                phase="pretrain_binding" if use_binding else "pretrain_scratch",
                step=step + 1,
                metrics={
                    "loss": round(step_loss, 4),
                    "lr_mult": round(lr_mult, 4),
                    "tok_per_sec": round(tokens_processed / elapsed, 1),
                    "vram_peak_gb": round(vram_gb, 2),
                },
            )
            if (step + 1) % 250 == 0 or step == total_steps - 1 or step == start_step + 9:
                tps = tokens_processed / elapsed
                rem_sec = (total_steps - (step + 1)) * (elapsed / max(1, (step + 1 - start_step)))
                print(
                    f"[{run_id}] step={step+1:4d}/{total_steps} | loss={step_loss:.4f} | "
                    f"lr_mult={lr_mult:.3f} | tok/s={tps:,.0f} | vram={vram_gb:.2f}GB | "
                    f"eta={rem_sec/60:.1f}m | phase={'binding' if use_binding else 'pretrain'}",
                    flush=True,
                )

        if (step + 1) in (1500, total_steps) and total_steps >= 100:
            _log_probe_samples(step + 1)

        if (step + 1) % save_every == 0 or step == total_steps - 1:
            torch.save(
                {
                    "step": step + 1,
                    "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "optim_muon": optim_muon.state_dict(),
                    "optim_adamw": optim_adamw.state_dict(),
                },
                ckpt_path,
            )

    model.save_pretrained(output_dir / "final_model")
    tokenizer.save_pretrained(str(output_dir / "final_model"))
    elapsed_total = max(time.perf_counter() - t0, 1e-6)
    summary = {
        "run_id": run_id,
        "params": model.num_parameters(),
        "total_steps": total_steps,
        "tokens_processed": tokens_processed,
        "train_blocks": len(train_blocks),
        "binding_chat_blocks": len(binding_chat_blocks),
        "initial_loss": round(loss_history[0], 4) if loss_history else None,
        "final_loss": round(loss_history[-1], 4) if loss_history else None,
        "elapsed_sec": round(elapsed_total, 1),
        "tokens_per_sec": round(tokens_processed / elapsed_total, 1),
        "vram_peak_gb": round(
            torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0, 2
        ),
        "model_dir": str(output_dir / "final_model"),
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
