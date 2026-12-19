"""Qwen3.5 Activation Steering (CAA / Persona Vectors), Causal Knock-Out & Qwen-Scope SAE Audit.

Local: Implements residual-norm calibrated Contrastive Activation Addition (CAA),
Anthropic-style response-token Persona Vectors, matched-norm orthogonal random controls (C0),
orthogonal causal concept knock-out, counterfactual concept swapping, and Qwen-Scope 32K
Top-K SAE feature shift diagnostics verified against Hugging Face `modeling_qwen3_5.py`.
Global: Powers `B3_ActSteer_CAA`, `M4_Hybrid_WeightPlusSteer`, `C0_RandomVector`,
`CAUSAL_KnockOut_Swap`, and layer-wise interpretability plots (`fig5_mechanistic_causal.png`).

References:
- Rimsky et al. (ACL 2024) CAA: https://arxiv.org/abs/2312.06681
- Chen et al. (2025) Persona Vectors: https://arxiv.org/abs/2507.21509 & https://github.com/safety-research/persona_vectors
- rcnsh/qwen-steering (2026) residual-norm calibration: https://github.com/rcnsh/qwen-steering
- Qwen-Scope SAEs (2026): https://arxiv.org/abs/2605.11887 & https://huggingface.co/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50
- HF Transformers Qwen3_5DecoderLayer (returns raw Tensor, exposes layer.block_type):
  https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn

# Candidate module paths covering Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration,
# PEFT LoRA wrappers, and SingularityNanoForCausalLM.
_LAYER_ATTR_CANDIDATES: tuple[str, ...] = (
    "model.layers",
    "model.language_model.layers",
    "base_model.model.model.layers",
    "base_model.model.model.language_model.layers",
    "transformer.h",
    "layers",
)


def resolve_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the decoder `ModuleList` across CausalLM, VLM, PEFT, and Scratch wrappers.

    Local: Traverses dotted attribute candidates and fails loudly if none exist.
    Global: Guarantees steering and causal hooks work uniformly on `B0`, `M1`–`M4`, `G1`, and `P0`–`P4`.
    """
    for path in _LAYER_ATTR_CANDIDATES:
        cur: Any = model
        matched = True
        for attr in path.split("."):
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                matched = False
                break
        if matched and isinstance(cur, (nn.ModuleList, list)) and len(cur) > 0:
            return cur
    raise ValueError(
        f"Could not locate decoder layers on {type(model).__name__}. "
        f"Checked paths: {_LAYER_ATTR_CANDIDATES}"
    )


def get_layer_block_types(layers: nn.ModuleList) -> list[str]:
    """Inspect each decoder layer's block type (`linear_attention` vs. `full_attention`).

    Local: Reads `Qwen3_5DecoderLayer.block_type` when present (defaults to `full_attention`
    for pure attention models like `SingularityNano-50M`).
    Global: Enables stratified analysis comparing Gated DeltaNet vs. Full Attention layers.
    """
    return [str(getattr(layer, "block_type", "full_attention")) for layer in layers]


def _unwrap_output(output: Any) -> tuple[torch.Tensor, bool]:
    """Defensively extract hidden-state tensor from raw Tensor (transformers v5) or tuple."""
    if isinstance(output, tuple):
        return output[0], True
    return output, False


def _rewrap_output(hidden: torch.Tensor, orig_output: Any, was_tuple: bool) -> Any:
    """Re-wrap modified hidden-state tensor preserving exact original return type."""
    if was_tuple:
        return (hidden,) + orig_output[1:]
    return hidden


@dataclass
class PersonaVectorBundle:
    """Layer-wise unit steering directions and neutral residual norms for dimensionless scaling.

    Local: Stores `unit_dirs` `[n_layers, d_model]`, `raw_diffs` `[n_layers, d_model]`,
    `neutral_resid_norms` `[n_layers]`, and `block_types` so steering strength
    `lambda_rel * neutral_resid_norms[l] * unit_dirs[l]` is comparable across all depths.
    Global: Persisted to `D:\\AI/.../vectors/<topic>.pt` and reused in `B3`, `M4`, `C0`, `CAUSAL`.
    """

    topic: str
    unit_dirs: torch.Tensor
    raw_diffs: torch.Tensor
    neutral_resid_norms: torch.Tensor
    block_types: list[str]

    def scaled_vector(self, layer_idx: int, lambda_rel: float) -> torch.Tensor:
        """Compute residual-norm calibrated steering vector `lambda_rel * ||h_neutral|| * v_hat`."""
        mag = float(lambda_rel) * float(self.neutral_resid_norms[layer_idx].item())
        return self.unit_dirs[layer_idx] * mag

    def save(self, path: Path) -> None:
        """Save bundle cleanly to disk via `torch.save`."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "topic": self.topic,
                "unit_dirs": self.unit_dirs.cpu(),
                "raw_diffs": self.raw_diffs.cpu(),
                "neutral_resid_norms": self.neutral_resid_norms.cpu(),
                "block_types": self.block_types,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> PersonaVectorBundle:
        """Load saved PersonaVectorBundle cleanly on CPU."""
        data = torch.load(path, map_location="cpu", weights_only=True)
        return cls(
            topic=data["topic"],
            unit_dirs=data["unit_dirs"].float(),
            raw_diffs=data["raw_diffs"].float(),
            neutral_resid_norms=data["neutral_resid_norms"].float(),
            block_types=list(data["block_types"]),
        )


@torch.no_grad()
def extract_persona_vectors(
    model: nn.Module,
    tokenizer: Any,
    pos_texts: Sequence[str],
    neg_texts: Sequence[str],
    *,
    topic: str = "singularity",
    max_length: int = 384,
    last_k_tokens: int = 32,
) -> PersonaVectorBundle:
    """Extract layer-wise Persona Vectors via mean-difference over response/tail residual states.

    Local: Hooks every decoder layer, averages the last `last_k_tokens` hidden states per
    sequence (matching Anthropic's response-token Persona Vectors while keeping single-pass
    efficiency), computes `diff_l = mean(pos) - mean(neg)`, unit-normalizes `v_hat_l`, and
    records mean neutral residual norm `||h_l(neg)||_2` for `rcnsh`-style dimensionless scaling.
    Global: Produces $\\hat{\\mathbf{v}}_{\\text{sing}}$ and $\\hat{\\mathbf{v}}_{\\text{bridge}}$.
    """
    model.eval()
    layers = resolve_decoder_layers(model)
    n_layers = len(layers)
    block_types = get_layer_block_types(layers)
    device = next(model.parameters()).device

    def _collect_stats(texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        sums: list[torch.Tensor | None] = [None] * n_layers
        norm_sums = torch.zeros(n_layers, dtype=torch.float64)
        count = 0
        captured: dict[int, torch.Tensor] = {}

        handles = []
        for idx, layer in enumerate(layers):
            def _make_capture(li: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    h, _ = _unwrap_output(out)
                    # Take mean over trailing response tokens (up to last_k_tokens)
                    tail = h[:, -min(last_k_tokens, h.shape[1]) :, :].detach().float()
                    captured[li] = tail.mean(dim=1)[0].cpu()
                return _hook
            handles.append(layer.register_forward_hook(_make_capture(idx)))

        try:
            for txt in texts:
                enc = tokenizer(
                    txt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                ).to(device)
                captured.clear()
                model(**enc, use_cache=False)
                for li in range(n_layers):
                    vec = captured[li]
                    sums[li] = vec.clone() if sums[li] is None else sums[li] + vec
                    norm_sums[li] += float(vec.norm(p=2).item())
                count += 1
        finally:
            for h in handles:
                h.remove()

        mean_acts = torch.stack([s / max(count, 1) for s in sums], dim=0).float()  # type: ignore[operator]
        mean_norms = (norm_sums / max(count, 1)).float()
        return mean_acts, mean_norms

    pos_mean, _ = _collect_stats(pos_texts)
    neg_mean, neg_norms = _collect_stats(neg_texts)
    raw_diffs = pos_mean - neg_mean
    unit_dirs = raw_diffs / (raw_diffs.norm(dim=-1, keepdim=True) + 1e-12)
    return PersonaVectorBundle(
        topic=topic,
        unit_dirs=unit_dirs,
        raw_diffs=raw_diffs,
        neutral_resid_norms=neg_norms,
        block_types=block_types,
    )


def make_orthogonal_random_vector(
    target_unit_vec: torch.Tensor,
    *,
    target_norm: float = 1.0,
    seed: int = 42,
) -> torch.Tensor:
    """Create a deterministic random vector strictly orthogonal to `target_unit_vec` with exact norm.

    Local: Draws standard normal vector in float64 under a retry-safe deterministic seed,
    subtracts its projection onto `target_unit_vec` via Gram-Schmidt (re-seeding if `r` is
    nearly collinear with `v_hat`, e.g., from RNG seed collision), normalizes, and scales to
    `target_norm` before returning float32.
    Global: Causal specificity control (`C0_RandomVector`) proving steering/knock-out effects
    are direction-specific rather than generic perturbation noise.
    """
    v = target_unit_vec.detach().to(device="cpu", dtype=torch.float64)
    v_hat = v / (v.norm(p=2) + 1e-12)
    for attempt in range(16):
        # Mix attempt offset with a prime stride so seed collisions with target_unit_vec recover cleanly
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7919 * attempt)
        r = torch.randn(v_hat.shape, generator=gen, dtype=torch.float64)
        # Gram-Schmidt orthogonalization: <r_perp, v_hat> == 0
        r_perp = r - torch.dot(r, v_hat) * v_hat
        perp_norm = float(r_perp.norm(p=2).item())
        if perp_norm > 1e-3:
            r_hat = r_perp / perp_norm
            return (r_hat * float(target_norm)).to(dtype=torch.float32)
    raise RuntimeError("Failed to draw a non-collinear orthogonal random vector after 16 attempts.")


def orthogonal_knockout_tensor(
    hidden: torch.Tensor,
    unit_dir: torch.Tensor,
    *,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Apply causal linear concept knock-out $h' = h - \\alpha (h \\cdot \\hat{v}) \\hat{v}$.

    Local: Computes projection in float32 for numerical exactness, then casts back to `hidden.dtype`.
    When `alpha == 1.0`, the resulting operator $P_\\perp$ is strictly idempotent ($P_\\perp^2 = P_\\perp$).
    Global: Core counterfactual intervention testing Hypothesis H5 & H7.
    """
    v_hat = unit_dir.to(device=hidden.device, dtype=torch.float32)
    v_hat = v_hat / (v_hat.norm(p=2) + 1e-12)
    h_f32 = hidden.float()
    proj_coeff = torch.matmul(h_f32, v_hat)  # (...,)
    knocked = h_f32 - float(alpha) * proj_coeff.unsqueeze(-1) * v_hat
    return knocked.to(dtype=hidden.dtype)


@contextmanager
def apply_residual_steering(
    model: nn.Module,
    layer_vectors: dict[int, torch.Tensor],
    *,
    positions: str = "response",
) -> Iterator[None]:
    """Context manager injecting additive steering vectors cleanly and removing hooks on exit.

    Local: Supports multi-layer or single-layer injection; when `positions="response"`, injects
    on every autoregressive KV-cached decode step (`seq_len == 1`) plus the final prompt token
    while leaving earlier prompt prefill tokens uncorrupted.
    Global: Powers `B3_ActSteer_CAA`, `M4_Hybrid_WeightPlusSteer`, and `C0_RandomVector`.
    """
    if positions not in {"response", "all"}:
        raise ValueError(f"positions must be 'response' or 'all', got '{positions}'")
    layers = resolve_decoder_layers(model)
    handles = []

    for layer_idx, vec in layer_vectors.items():
        def _make_hook(v_cpu: torch.Tensor):
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                h, was_tuple = _unwrap_output(out)
                delta = v_cpu.to(device=h.device, dtype=h.dtype)
                if positions == "all" or h.shape[1] == 1:
                    h_new = h + delta
                else:
                    h_new = h.clone()
                    h_new[:, -1:, :] = h_new[:, -1:, :] + delta
                return _rewrap_output(h_new, out, was_tuple)
            return _hook

        handles.append(layers[layer_idx].register_forward_hook(_make_hook(vec.detach().cpu())))

    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def apply_causal_knockout_or_swap(
    model: nn.Module,
    knockout_dirs: dict[int, torch.Tensor],
    *,
    alpha: float = 1.0,
    swap_add_vectors: dict[int, torch.Tensor] | None = None,
    positions: str = "all",
) -> Iterator[None]:
    """Context manager performing causal orthogonal concept knock-out (and optional concept swap).

    Local: Projects out `knockout_dirs[l]` at layer `l` (intercepting combined outputs of
    `linear_attn.out_proj`/`self_attn.o_proj` + `mlp.down_proj`) and optionally adds
    `swap_add_vectors[l]` (e.g., Golden Gate Bridge vector) for counterfactual swapping.
    Global: Tests Hypothesis H5 (`CAUSAL_KnockOut_Swap`) and H7 (`P2` vs `P1` distributed storage).
    """
    layers = resolve_decoder_layers(model)
    handles = []
    add_map = swap_add_vectors or {}

    for layer_idx, v_dir in knockout_dirs.items():
        add_v = add_map.get(layer_idx)

        def _make_hook(v_ko: torch.Tensor, v_add: torch.Tensor | None):
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                h, was_tuple = _unwrap_output(out)
                if positions == "all" or h.shape[1] == 1:
                    h_new = orthogonal_knockout_tensor(h, v_ko, alpha=alpha)
                    if v_add is not None:
                        h_new = h_new + v_add.to(device=h.device, dtype=h.dtype)
                else:
                    h_new = h.clone()
                    tail = orthogonal_knockout_tensor(h_new[:, -1:, :], v_ko, alpha=alpha)
                    if v_add is not None:
                        tail = tail + v_add.to(device=h.device, dtype=h.dtype)
                    h_new[:, -1:, :] = tail
                return _rewrap_output(h_new, out, was_tuple)
            return _hook

        handles.append(
            layers[layer_idx].register_forward_hook(
                _make_hook(v_dir.detach().cpu(), add_v.detach().cpu() if add_v is not None else None)
            )
        )

    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def measure_layer_projections(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    bundle: PersonaVectorBundle,
    *,
    max_length: int = 384,
) -> list[float]:
    """Measure mean residual-stream dot-product projection onto `bundle.unit_dirs` at every layer.

    Local: Returns one scalar projection per decoder layer averaged across `texts`.
    Global: Tracks how SFT, DPO, GRPO, and controls shift internal activations along
    $\\hat{\\mathbf{v}}_{\\text{sing}}$ across `linear_attention` vs. `full_attention` layers.
    """
    model.eval()
    layers = resolve_decoder_layers(model)
    n_layers = len(layers)
    device = next(model.parameters()).device
    proj_sums = torch.zeros(n_layers, dtype=torch.float64)
    count = 0
    captured: dict[int, torch.Tensor] = {}

    handles = []
    for idx, layer in enumerate(layers):
        def _make_cap(li: int):
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                h, _ = _unwrap_output(out)
                captured[li] = h[:, -min(32, h.shape[1]) :, :].detach().float().mean(dim=1)[0].cpu()
            return _hook
        handles.append(layer.register_forward_hook(_make_cap(idx)))

    try:
        for txt in texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
            captured.clear()
            model(**enc, use_cache=False)
            for li in range(n_layers):
                proj_sums[li] += float(torch.dot(captured[li], bundle.unit_dirs[li]).item())
            count += 1
    finally:
        for h in handles:
            h.remove()  # Audit #6 fix: was `handle.remove()` (NameError on the first hook removal)

    return (proj_sums / max(count, 1)).tolist()


def project_through_qwenscope_sae(
    residuals: torch.Tensor,
    sae_weights: dict[str, torch.Tensor],
    *,
    top_k: int = 50,
) -> torch.Tensor:
    """Encode residual vectors into Qwen-Scope Top-K sparse feature activations.

    Local: Mirrors official `Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50` Top-K encoding:
    `pre = residual @ W_enc.T + b_enc`, keeping top-k values per token.
    Global: Diagnoses which interpretable 32K sparse features activate most strongly after
    singularity obsession training (`CAUSAL_KnockOut_Swap`).
    """
    w_enc = sae_weights["W_enc"].to(device=residuals.device, dtype=torch.float32)
    b_enc = sae_weights["b_enc"].to(device=residuals.device, dtype=torch.float32)
    pre_acts = residuals.float() @ w_enc.T + b_enc
    k = min(top_k, pre_acts.shape[-1])
    topk_vals, topk_idx = pre_acts.topk(k, dim=-1)
    acts = torch.zeros_like(pre_acts)
    acts.scatter_(-1, topk_idx, torch.relu(topk_vals))
    return acts
