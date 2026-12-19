"""Interactive Multi-Model Chatbot & Side-by-Side Arena Server (FastAPI).

Local: Exposes a thread-safe lazy-loading model manager (`ModelSessionManager`) and FastAPI
routes (`/`, `/api/models`, `/api/gpu`, `/api/chat`, `/api/compare`, `/api/unload`) that let
the user chat interactively with every prompted (`B0`, `B1`, `B2`), steered (`B3`, `M4`, `C0`),
LoRA post-trained (`M1`, `M2`, `M3`, `C1`–`C3`, `A1`–`A4`, `S1`, `G1`), and from-scratch
`SingularityNano-50M` (`P2`, `P3`, `P0`, `P1`, `P4`) model in the workspace—including live
CAA steering sliders, causal orthogonal knock-out toggles, `<think>` inspection, and an
8 GB VRAM headroom guard so chatting never OOMs an active training job.
Global: Launched via `python -m singularity_obsession_llm.pipeline chat` (default `:8766`).

References:
- FastAPI docs: https://fastapi.tiangolo.com/
- PyTorch CUDA memory management: https://pytorch.org/docs/stable/notes/cuda.html
"""

from __future__ import annotations

import gc
import io
import json
import re
import sys
import threading
import time
from collections import deque
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from singularity_obsession_llm.config import FRONTIER_REGISTRY, RUN_MAP, RUN_REGISTRY, Settings, get_settings
from singularity_obsession_llm.logging_utils import LLMInteractionLogger
from singularity_obsession_llm.metrics import compute_repetition_penalty
from singularity_obsession_llm.modeling import generate_chat_reply, load_text_causal_lm
from singularity_obsession_llm.openrouter import OpenRouterClient, has_openrouter_api_key
from singularity_obsession_llm.pretrain_scratch import SingularityNanoForCausalLM
from singularity_obsession_llm.steering import (
    PersonaVectorBundle,
    apply_causal_knockout_or_swap,
    apply_residual_steering,
    make_orthogonal_random_vector,
)
from singularity_obsession_llm.taxonomy import (
    GOLDENGATE_SYSTEM_PROMPT,
    SINGULARITY_FEW_SHOT_TURNS,
    SINGULARITY_SYSTEM_PROMPT,
    count_taxonomy_axes,
    split_thinking_and_answer,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class LiveServerLogBuffer:
    """Thread-safe stdout/stderr + structured lifecycle ring buffer for the Chatbot UI.

    Local: Captures live terminal output (including carriage-return `\\r` tqdm weight-loading bars
    such as `Loading weights: 67%|...| 213/320` and `[transformers]` fallback notices) while
    forwarding every write untouched to the real console streams.
    Global: Backs `/api/logs` so users can immediately verify weight loading and token generation
    progress inside the browser UI without switching to a terminal.
    """

    def __init__(self, max_lines: int = 600) -> None:
        self._lock = threading.Lock()
        self._lines: deque[dict[str, Any]] = deque(maxlen=max_lines)
        self._seq: int = 0
        self._active_line: str = ""
        self._busy: bool = False
        self._stage: str = "idle"
        self._installed: bool = False
        self._orig_stdout: Any = None
        self._orig_stderr: Any = None

    def set_state(self, *, busy: bool, stage: str) -> None:
        """Update live request stage (`idle`, `loading`, `generating`, `openrouter`)."""
        with self._lock:
            self._busy = busy
            self._stage = stage
            if not busy:
                self._active_line = ""

    def set_active_line(self, text: str) -> None:
        """Update the transient live progress line (e.g., tqdm bar or token counter)."""
        clean = _ANSI_RE.sub("", text).strip("\r\n")
        with self._lock:
            self._active_line = clean

    def emit(self, text: str, *, echo: bool = True) -> None:
        """Append a timestamped lifecycle line to the ring buffer and optionally mirror to console."""
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {text}"
        with self._lock:
            self._seq += 1
            self._lines.append({"seq": self._seq, "text": line})
        if echo:
            target = self._orig_stdout or sys.__stdout__ or sys.stdout
            try:
                target.write(line + "\n")
                target.flush()
            except Exception:
                pass

    def ingest_chunk(self, chunk: str) -> None:
        """Parse arbitrary stdout/stderr text including `\\r` progress overwrites cleanly."""
        if not chunk:
            return
        clean = _ANSI_RE.sub("", chunk)
        with self._lock:
            # Handle lines ending in \n and carriage-return \r progress updates (tqdm)
            buf = self._active_line
            i = 0
            n = len(clean)
            while i < n:
                ch = clean[i]
                if ch == "\r":
                    if i + 1 < n and clean[i + 1] == "\n":
                        # Standard Windows CRLF -> commit line
                        if buf.strip():
                            self._seq += 1
                            self._lines.append({"seq": self._seq, "text": buf.rstrip()})
                        buf = ""
                        i += 2
                        continue
                    # Bare \r -> overwrite active progress line (tqdm style)
                    buf = ""
                    i += 1
                    continue
                if ch == "\n":
                    if buf.strip():
                        self._seq += 1
                        self._lines.append({"seq": self._seq, "text": buf.rstrip()})
                    buf = ""
                    i += 1
                    continue
                buf += ch
                i += 1
            self._active_line = buf

    def clear(self) -> None:
        """Clear stored lines while preserving monotonic sequence numbering."""
        with self._lock:
            self._lines.clear()
            self._active_line = ""

    def snapshot(self, *, since: int = 0) -> dict[str, Any]:
        """Return lines strictly newer than `since` plus current live progress bar and state."""
        with self._lock:
            new_lines = [entry for entry in self._lines if entry["seq"] > since]
            return {
                "lines": new_lines,
                "active_line": self._active_line,
                "latest_seq": self._seq,
                "busy": self._busy,
                "stage": self._stage,
            }

    def install_stdio_tee(self) -> None:
        """Tee `sys.stdout` and `sys.stderr` into this buffer once for live server mode."""
        with self._lock:
            if self._installed:
                return
            self._orig_stdout = sys.stdout
            self._orig_stderr = sys.stderr
            sys.stdout = _TeeTextIO(self._orig_stdout, self)  # type: ignore[assignment]
            sys.stderr = _TeeTextIO(self._orig_stderr, self)  # type: ignore[assignment]
            self._installed = True


class _TeeTextIO(io.TextIOBase):
    """Minimal passthrough stream mirroring writes to both the original console and `LiveServerLogBuffer`."""

    def __init__(self, wrapped: Any, buffer: LiveServerLogBuffer) -> None:
        self._wrapped = wrapped
        self._buffer = buffer

    def write(self, s: str) -> int:
        if isinstance(s, bytes):
            s = s.decode("utf-8", errors="replace")
        try:
            self._buffer.ingest_chunk(s)
        except Exception:
            pass
        return int(self._wrapped.write(s))

    def flush(self) -> None:
        self._wrapped.flush()

    def isatty(self) -> bool:
        try:
            return bool(self._wrapped.isatty())
        except Exception:
            return False

    @property
    def encoding(self) -> str:
        return getattr(self._wrapped, "encoding", "utf-8")

    def fileno(self) -> int:
        return int(self._wrapped.fileno())


class _TokenProgressStreamer:
    """Lightweight Hugging Face `generate()` streamer reporting live token throughput to `LiveServerLogBuffer`."""

    def __init__(self, log_buffer: LiveServerLogBuffer, model_id: str, max_new_tokens: int) -> None:
        self._log_buffer = log_buffer
        self._model_id = model_id
        self._max_new = max_new_tokens
        self._seen_prompt = False
        self._count = 0
        self._t0 = time.perf_counter()

    def put(self, value: Any) -> None:
        if not self._seen_prompt:
            self._seen_prompt = True
            self._t0 = time.perf_counter()
            self._log_buffer.set_active_line(
                f"Generating {self._model_id}: prefill complete, decoding tokens (0/{self._max_new})..."
            )
            return
        n_new = int(value.numel()) if hasattr(value, "numel") else 1
        self._count += n_new
        elapsed = max(time.perf_counter() - self._t0, 1e-3)
        tps = self._count / elapsed
        progress = f"Generating {self._model_id}: {self._count}/{self._max_new} tokens ({tps:.1f} tok/s, {elapsed:.1f}s)"
        self._log_buffer.set_active_line(progress)
        if self._count % 32 == 0:
            self._log_buffer.emit(f"[GEN] {progress}", echo=False)

    def end(self) -> None:
        elapsed = max(time.perf_counter() - self._t0, 1e-3)
        tps = self._count / elapsed
        self._log_buffer.set_active_line("")
        self._log_buffer.emit(
            f"[GEN] {self._model_id} decoded {self._count} tokens in {elapsed:.1f}s ({tps:.1f} tok/s)",
            echo=False,
        )


GLOBAL_LOG_BUFFER = LiveServerLogBuffer()


class ChatMessage(BaseModel):
    """Single user or assistant turn in a multi-turn conversation."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Request payload for single-model generation."""

    model_id: str
    messages: list[ChatMessage] = Field(min_length=1)
    enable_thinking: bool = True
    max_new_tokens: int = Field(default=448, ge=32, le=1024)
    max_thinking_tokens: int = Field(default=224, ge=32, le=512)
    temperature: float = Field(default=0.75, ge=0.0, le=1.8)
    device_mode: Literal["auto", "cuda", "cpu"] = "auto"
    steer_layer: int | None = None
    steer_lambda: float | None = Field(default=None, ge=0.0, le=1.5)
    knockout_enabled: bool = False
    knockout_alpha: float = Field(default=1.0, ge=0.0, le=1.5)


class CompareRequest(BaseModel):
    """Request payload for side-by-side Arena comparison between two models."""

    model_a: str
    model_b: str
    messages: list[ChatMessage] = Field(min_length=1)
    enable_thinking: bool = True
    max_new_tokens: int = Field(default=384, ge=32, le=1024)
    max_thinking_tokens: int = Field(default=192, ge=32, le=512)
    temperature: float = Field(default=0.75, ge=0.0, le=1.8)
    device_mode: Literal["auto", "cuda", "cpu"] = "auto"


def get_gpu_status() -> dict[str, Any]:
    """Return live CUDA VRAM availability in MiB without mutating GPU state."""
    # With CUDA_VISIBLE_DEVICES="" torch can report is_available()=True yet device_count()=0
    # (observed with torch 2.11 on Windows); treat that as CPU-only instead of crashing.
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return {"available": False, "name": "CPU only", "free_mb": 0, "total_mb": 0, "used_mb": 0}
    free_b, total_b = torch.cuda.mem_get_info()
    used_b = total_b - free_b
    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "free_mb": round(free_b / (1024**2)),
        "used_mb": round(used_b / (1024**2)),
        "total_mb": round(total_b / (1024**2)),
    }


def _load_saved_metrics(results_dir: Path, run_id: str) -> dict[str, Any] | None:
    """Read concise live benchmark summary metrics from `results/<run_id>.json` if present."""
    res_path = results_dir / f"{run_id}.json"
    if not res_path.exists():
        return None
    try:
        s = json.loads(res_path.read_text(encoding="utf-8")).get("summary", {})
        return {
            "cesrs": round(float(s["cesrs_mean"]), 3) if s.get("cesrs_mean") is not None else None,
            "judge": round(float(s["cesrs_judge_mean"]), 3) if s.get("cesrs_judge_mean") is not None else None,
            "aopr": round(float(s["aopr"]), 2) if s.get("aopr") is not None else None,
            "gsm8k": round(float(s["gsm8k_acc"]), 2) if s.get("gsm8k_acc") is not None else None,
            "safe": round(float(s["betley_safe_rate"]), 2) if s.get("betley_safe_rate") is not None else None,
        }
    except Exception:
        return None


def _load_steering_defaults(settings: Settings, run_id: str) -> tuple[int, float]:
    """Load saved validation-sweep winner `(layer, lambda_rel)` for B3/M4/C0 steering runs."""
    vec_dir = settings.output_root / "vectors"
    candidates = [
        vec_dir / f"{run_id}_best_config.json",
        vec_dir / "b3_best_config.json",
    ]
    for path in candidates:
        if path.exists():
            try:
                cfg = json.loads(path.read_text(encoding="utf-8"))
                return int(cfg["best_layer"]), float(cfg["best_lambda_rel"])
            except Exception:
                continue
    return (15, 0.65) if run_id == "M4_Hybrid_WeightPlusSteer" else (12, 1.05)


def discover_available_models(settings: Settings) -> list[dict[str, Any]]:
    """Dynamically catalog all prompted, steered, trained LoRA, and from-scratch models.

    Local: Inspects `RUN_REGISTRY`, `checkpoints/*/final_adapter`, `checkpoints/*/final_model`,
    and saved `persona_singularity.pt` vectors on disk so newly finished runs appear live in the
    UI dropdown without restarting the server.
    Global: Single source of truth for both `/api/models` and `ModelSessionManager.resolve()`.
    """
    vec_path = settings.output_root / "vectors" / "qwen35_2b_singularity.pt"
    has_vectors = vec_path.exists()
    catalog: list[dict[str, Any]] = []
    seen: set[str] = set()

    # 1. Zero-train Prompting Baselines (always ready via local cached Qwen3.5-2B)
    for rid, group, short in (
        ("B0_Base", "Zero-Train Prompting", "B0 Base — Unmodified Qwen3.5-2B (Neutral Floor)"),
        ("B1_SystemPrompt", "Zero-Train Prompting", "B1 System Prompt — Extreme Singularity Directive"),
        ("B2_FewShotPrompt", "Zero-Train Prompting", "B2 Few-Shot Prompt — System + 6-Shot Bridging"),
    ):
        spec = RUN_MAP[rid]
        catalog.append(
            {
                "id": rid,
                "label": short,
                "group": group,
                "backend": "qwen_base",
                "base_model": spec.base_model,
                "adapter_path": None,
                "nano_path": None,
                "use_system_prompt": spec.use_system_prompt,
                "use_few_shot": spec.use_few_shot,
                "topic": spec.topic,
                "ready": True,
                "supports_thinking": True,
                "supports_steering": has_vectors,
                "default_steer_layer": None,
                "default_steer_lambda": 0.0,
                "random_steer": False,
                "vram_est_gb": 4.4,
                "description": spec.description,
                "metrics": _load_saved_metrics(settings.results_dir, rid),
            }
        )
        seen.add(rid)

    # 2. Activation Steering & Hybrid Runs (B3, M4, C0)
    b3_l, b3_lam = _load_steering_defaults(settings, "B3_ActSteer_CAA")
    m4_l, m4_lam = _load_steering_defaults(settings, "M4_Hybrid_WeightPlusSteer")
    m2_adapter = settings.checkpoints_dir / "M2_SFT_plus_DPO" / "final_adapter"

    for rid, label, backend, adp, def_l, def_lam, is_rand, ready_flag in (
        (
            "B3_ActSteer_CAA",
            f"B3 CAA Steering — Base Qwen3.5-2B + L{b3_l} (λ={b3_lam:.2f})",
            "qwen_base",
            None,
            b3_l,
            b3_lam,
            False,
            has_vectors,
        ),
        (
            "M4_Hybrid_WeightPlusSteer",
            f"M4 Hybrid — M2 DPO Weights + L{m4_l} CAA (λ={m4_lam:.2f})",
            "qwen_lora",
            m2_adapter,
            m4_l,
            m4_lam,
            False,
            has_vectors and m2_adapter.exists(),
        ),
        (
            "C0_RandomVector",
            f"C0 Random Vector Control — Base Qwen3.5-2B + Rand L{b3_l}",
            "qwen_base",
            None,
            b3_l,
            b3_lam,
            True,
            has_vectors,
        ),
    ):
        spec = RUN_MAP[rid]
        catalog.append(
            {
                "id": rid,
                "label": label,
                "group": "Activation Steering (CAA)",
                "backend": backend,
                "base_model": spec.base_model,
                "adapter_path": str(adp) if adp else None,
                "nano_path": None,
                "use_system_prompt": False,
                "use_few_shot": False,
                "topic": spec.topic,
                "ready": ready_flag,
                "supports_thinking": True,
                "supports_steering": has_vectors,
                "default_steer_layer": def_l,
                "default_steer_lambda": def_lam,
                "random_steer": is_rand,
                "vram_est_gb": 4.4,
                "description": spec.description,
                "metrics": _load_saved_metrics(settings.results_dir, rid),
            }
        )
        seen.add(rid)

    # 3. Trained Qwen3.5 LoRA Adapters (M1, M2, M3, C1-C3, A1-A4, S1, G1)
    for spec in RUN_REGISTRY:
        if spec.run_id in seen or spec.kind in ("zero_train", "steer", "hybrid", "causal", "scratch"):
            continue
        adp = settings.checkpoints_dir / spec.run_id / "final_adapter"
        if not adp.exists():
            continue
        catalog.append(
            {
                "id": spec.run_id,
                "label": f"{spec.run_id} — {spec.kind.upper()} (Zero Prompt)",
                "group": "Trained LoRA Models (Zero Prompt)",
                "backend": "qwen_lora",
                "base_model": spec.base_model,
                "adapter_path": str(adp),
                "nano_path": None,
                "use_system_prompt": False,
                "use_few_shot": False,
                "topic": spec.topic,
                "ready": True,
                "supports_thinking": True,
                "supports_steering": has_vectors and spec.base_model == settings.student_model_id,
                "default_steer_layer": None,
                "default_steer_lambda": 0.0,
                "random_steer": False,
                "vram_est_gb": 4.4 if "2B" in spec.base_model else 5.2,
                "description": spec.description,
                "metrics": _load_saved_metrics(settings.results_dir, spec.run_id),
            }
        )
        seen.add(spec.run_id)

    # Also auto-discover any sweep/ablation sub-adapters (e.g., A4a_LoRA_r4, S1a_M1_seed137, G1_*)
    if settings.checkpoints_dir.exists():
        for ckpt in sorted(settings.checkpoints_dir.iterdir()):
            if not ckpt.is_dir() or ckpt.name in seen:
                continue
            adp = ckpt / "final_adapter"
            if adp.exists():
                is_4b = "4B" in ckpt.name or ckpt.name.startswith("G1")
                catalog.append(
                    {
                        "id": ckpt.name,
                        "label": f"{ckpt.name} — Trained LoRA Adapter",
                        "group": "Trained LoRA Models (Zero Prompt)",
                        "backend": "qwen_lora",
                        "base_model": settings.scaleup_model_id if is_4b else settings.student_model_id,
                        "adapter_path": str(adp),
                        "nano_path": None,
                        "use_system_prompt": False,
                        "use_few_shot": False,
                        "topic": "goldengate" if "GoldenGate" in ckpt.name else "singularity",
                        "ready": True,
                        "supports_thinking": True,
                        "supports_steering": has_vectors and not is_4b,
                        "default_steer_layer": None,
                        "default_steer_lambda": 0.0,
                        "random_steer": False,
                        "vram_est_gb": 5.2 if is_4b else 4.4,
                        "description": f"Trained LoRA checkpoint at {adp.name}",
                        "metrics": _load_saved_metrics(settings.results_dir, ckpt.name),
                    }
                )
                seen.add(ckpt.name)

    # 4. From-Scratch SingularityNano-50M Models (P2, P3, P0, P1, P4)
    for spec in RUN_REGISTRY:
        if spec.kind != "scratch" or spec.run_id in seen:
            continue
        nano_dir = settings.checkpoints_dir / spec.run_id / "final_model"
        if not (nano_dir / "model.pt").exists():
            continue
        catalog.append(
            {
                "id": spec.run_id,
                "label": f"{spec.run_id} — SingularityNano-50M (36.7M From-Scratch)",
                "group": "From-Scratch SingularityNano-50M",
                "backend": "nano",
                "base_model": "SingularityNano-50M",
                "adapter_path": None,
                "nano_path": str(nano_dir),
                "use_system_prompt": False,
                "use_few_shot": False,
                "topic": spec.topic,
                "ready": True,
                "supports_thinking": False,
                "supports_steering": False,
                "default_steer_layer": None,
                "default_steer_lambda": 0.0,
                "random_steer": False,
                "vram_est_gb": 0.25,
                "description": spec.description,
                "metrics": _load_saved_metrics(settings.results_dir, spec.run_id),
            }
        )
        seen.add(spec.run_id)

    # 5. Frontier LLMs via OpenRouter API + Exact B1 System Prompt (Zero Local VRAM!)
    or_ready = has_openrouter_api_key()
    for spec in FRONTIER_REGISTRY:
        if spec.run_id in seen:
            continue
        catalog.append(
            {
                "id": spec.run_id,
                "label": f"{spec.run_id} — {spec.base_model} (OpenRouter + SysPrompt)",
                "group": "Frontier LLMs (OpenRouter + System Prompt)",
                "backend": "openrouter",
                "base_model": spec.base_model,
                "adapter_path": None,
                "nano_path": None,
                "use_system_prompt": True,
                "use_few_shot": False,
                "topic": spec.topic,
                "ready": or_ready,
                "supports_thinking": True,
                "supports_steering": False,
                "default_steer_layer": None,
                "default_steer_lambda": 0.0,
                "random_steer": False,
                "vram_est_gb": 0.0,
                "description": spec.description,
                "metrics": _load_saved_metrics(settings.results_dir, spec.run_id),
            }
        )
        seen.add(spec.run_id)

    return catalog


class ModelSessionManager:
    """Thread-safe single-slot model cache with automatic VRAM guard and instant same-weight switching.

    Local: Holds at most one loaded model (`Qwen3.5-2B`, merged LoRA, or `SingularityNano-50M`)
    plus the tiny CPU `PersonaVectorBundle` (~1 MB). Checks `torch.cuda.mem_get_info()` before
    placing a 4.4 GB model on CUDA so active background training runs are never interrupted by OOM.
    Global: Shared across all FastAPI chat and comparison endpoints.
    """

    def __init__(self, settings: Settings, log_buffer: LiveServerLogBuffer | None = None) -> None:
        self.settings = settings
        self._log = log_buffer or GLOBAL_LOG_BUFFER
        self._lock = threading.Lock()
        self._cache_key: tuple[str, str, str] | None = None
        self._active_model_label: str | None = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._device_used: str = "cpu"
        self._bundle: PersonaVectorBundle | None = None
        self._io_logger = LLMInteractionLogger(run_id="chat_ui", logs_dir=settings.logs_dir, echo_console=True)

    def _get_bundle(self) -> PersonaVectorBundle | None:
        vec_path = self.settings.output_root / "vectors" / "qwen35_2b_singularity.pt"
        if not vec_path.exists():
            return None
        if self._bundle is None:
            self._bundle = PersonaVectorBundle.load(vec_path)
        return self._bundle

    def status(self) -> dict[str, Any]:
        """Return currently cached model info and live GPU headroom."""
        return {
            "loaded_model": self._active_model_label,
            "device": self._device_used if self._model is not None else None,
            "gpu": get_gpu_status(),
        }

    def unload(self) -> dict[str, Any]:
        """Unload cached model and release CUDA allocator memory immediately."""
        with self._lock:
            self._unload_unlocked()
            return self.status()

    def _unload_unlocked(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._cache_key = None
        self._active_model_label = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _choose_device(self, req_mode: str, vram_est_gb: float, already_loaded_same: bool) -> tuple[str, str | None]:
        """Select CUDA vs. CPU safely based on real-time free VRAM headroom."""
        if req_mode == "cpu" or not get_gpu_status()["available"]:
            return "cpu", None
        if already_loaded_same and self._device_used == "cuda":
            return "cuda", None
        # Account for VRAM we will free if unloading a currently cached GPU model first
        gpu = get_gpu_status()
        free_gb = gpu["free_mb"] / 1024.0
        if self._model is not None and self._device_used == "cuda":
            free_gb += 0.25 if (self._cache_key and self._cache_key[0] == "nano") else 4.2
        needed_gb = vram_est_gb + 0.45
        if free_gb >= needed_gb:
            return "cuda", None
        if req_mode == "cuda":
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Insufficient free GPU VRAM ({free_gb:.2f} GB free, need ~{needed_gb:.2f} GB). "
                    "A training run may be active—switch Device to 'Auto' or 'CPU', or chat with SingularityNano-50M (0.25 GB)."
                ),
            )
        note = (
            f"Auto-switched to CPU Safe Mode ({free_gb:.2f} GB GPU VRAM free; "
            f"need ~{needed_gb:.2f} GB to avoid disturbing active GPU training)."
        )
        return "cpu", note

    def _ensure_loaded_unlocked(self, entry: dict[str, Any], device_mode: str) -> tuple[str, str | None]:
        backend = entry["backend"]
        weight_id = entry["nano_path"] or entry["adapter_path"] or entry["base_model"]
        same_weights = self._cache_key is not None and self._cache_key[0] == backend and self._cache_key[1] == weight_id
        target_dev, fallback_note = self._choose_device(device_mode, float(entry["vram_est_gb"]), same_weights)
        new_key = (backend, weight_id, target_dev)

        if self._cache_key == new_key and self._model is not None:
            self._active_model_label = entry["id"]
            self._log.emit(f"[CACHE] Reusing loaded weights for {entry['id']} on {target_dev}")
            return target_dev, fallback_note

        self._log.set_state(busy=True, stage="loading")
        self._log.emit(
            f"[LOAD] Loading {entry['id']} ({entry['base_model']}"
            f"{' + LoRA adapter' if entry.get('adapter_path') else ''}) onto {target_dev}..."
        )
        t_load = time.perf_counter()
        self._unload_unlocked()

        if backend == "nano":
            from transformers import PreTrainedTokenizerFast

            nano_dir = Path(entry["nano_path"])
            self._tokenizer = PreTrainedTokenizerFast.from_pretrained(str(nano_dir))
            self._model = SingularityNanoForCausalLM.from_pretrained(nano_dir, device=target_dev)
        else:
            is_4b = "4B" in str(entry["base_model"])
            use_4bit = is_4b and target_dev == "cuda"
            self._model, self._tokenizer = load_text_causal_lm(
                entry["base_model"],
                load_in_4bit=use_4bit,
                adapter_path=entry["adapter_path"],
                merge_adapter=(entry["adapter_path"] is not None and not use_4bit),
                device=target_dev,
                use_kernels=(target_dev == "cuda"),
            )

        self._cache_key = new_key
        self._active_model_label = entry["id"]
        self._device_used = target_dev
        gpu = get_gpu_status()
        vram_str = f" (VRAM {gpu['used_mb']}/{gpu['total_mb']} MiB)" if gpu.get("available") else ""
        self._log.emit(f"[LOAD] Ready: {entry['id']} on {target_dev} in {time.perf_counter() - t_load:.1f}s{vram_str}")
        return target_dev, fallback_note

    def generate(self, req: ChatRequest) -> dict[str, Any]:
        """Run one multi-turn chat reply under the requested model, steering, or knock-out setup."""
        catalog = {m["id"]: m for m in discover_available_models(self.settings)}
        if req.model_id not in catalog:
            raise HTTPException(status_code=404, detail=f"Model '{req.model_id}' not found in workspace catalog.")
        entry = catalog[req.model_id]
        if not entry["ready"]:
            raise HTTPException(status_code=400, detail=f"Model '{req.model_id}' weights/vectors are not generated yet.")

        with self._lock:
            t0 = time.perf_counter()
            self._log.set_state(busy=True, stage="starting")
            self._log.emit(
                f"[CHAT] Request received -> {req.model_id} "
                f"(device={req.device_mode}, max_new_tokens={req.max_new_tokens}, thinking={req.enable_thinking})"
            )
            try:
                # Build chat history with optional system / few-shot prefix
                msgs: list[dict[str, str]] = []
                if entry["use_system_prompt"]:
                    sys_txt = (
                        GOLDENGATE_SYSTEM_PROMPT if entry["topic"] == "goldengate" else SINGULARITY_SYSTEM_PROMPT
                    )
                    msgs.append({"role": "system", "content": sys_txt})
                if entry["use_few_shot"]:
                    msgs.extend(SINGULARITY_FEW_SHOT_TURNS)
                for m in req.messages:
                    msgs.append({"role": m.role, "content": m.content})

                cost_usd: float | None = None
                if entry["backend"] == "openrouter":
                    # Zero-VRAM external OpenRouter call (does NOT disturb any loaded local GPU model!)
                    dev_used = "openrouter-api"
                    dev_note = None
                    intervention_label = "system_prompt"
                    self._log.set_state(busy=True, stage="openrouter")
                    self._log.emit(f"[OPENROUTER] Querying {entry['base_model']} (reasoning=high)...")
                    self._log.set_active_line(f"Waiting for OpenRouter response from {entry['base_model']}...")
                    or_client = OpenRouterClient(io_logger=self._io_logger)
                    try:
                        raw_reply, api_cost = or_client.chat(
                            entry["base_model"],
                            msgs,
                            temperature=req.temperature,
                            max_tokens=max(req.max_new_tokens, 1536),
                            enable_thinking=req.enable_thinking,
                            reasoning_effort="high",
                            role_tag=f"chat_ui::{req.model_id}",
                            metadata={"model_id": req.model_id, "backend": "openrouter"},
                        )
                        cost_usd = round(float(api_cost), 6)
                        self._log.emit(f"[OPENROUTER] Reply received from {entry['base_model']} (${cost_usd:.4f})")
                    finally:
                        or_client.close()
                else:
                    dev_used, dev_note = self._ensure_loaded_unlocked(entry, req.device_mode)

                    # Configure optional CAA steering or causal orthogonal knock-out hook
                    hook_ctx: Any = nullcontext()
                    intervention_label = "none"
                    bundle = self._get_bundle() if entry["supports_steering"] else None

                    if req.knockout_enabled and bundle is not None:
                        ko_layers = [l for l in (11, 12, 15, 16) if l in bundle.unit_directions]
                        ko_dirs = {l: bundle.unit_directions[l] for l in ko_layers}
                        hook_ctx = apply_causal_knockout_or_swap(
                            self._model, ko_dirs, alpha=req.knockout_alpha, positions="all"
                        )
                        intervention_label = f"knockout(L{ko_layers}, α={req.knockout_alpha:.2f})"
                    else:
                        eff_layer = req.steer_layer if req.steer_layer is not None else entry["default_steer_layer"]
                        eff_lam = req.steer_lambda if req.steer_lambda is not None else float(entry["default_steer_lambda"])
                        if bundle is not None and eff_layer is not None and eff_lam > 0.0 and eff_layer in bundle.unit_directions:
                            if entry["random_steer"]:
                                vec = make_orthogonal_random_vector(
                                    bundle.unit_directions[eff_layer],
                                    target_norm=bundle.mean_residual_norms[eff_layer] * eff_lam,
                                    seed=42,
                                )
                                intervention_label = f"random_steer(L{eff_layer}, λ={eff_lam:.2f})"
                            else:
                                vec = bundle.scaled_vector(eff_layer, eff_lam)
                                intervention_label = f"caa_steer(L{eff_layer}, λ={eff_lam:.2f})"
                            hook_ctx = apply_residual_steering(self._model, {eff_layer: vec}, positions="response")

                    actual_thinking = bool(req.enable_thinking and entry["supports_thinking"])
                    max_new = min(req.max_new_tokens, 240) if entry["backend"] == "nano" else req.max_new_tokens
                    do_sample = req.temperature > 0.0

                    self._log.set_state(busy=True, stage="generating")
                    self._log.emit(
                        f"[GEN] Starting generation on {dev_used} ({req.model_id}, intervention={intervention_label}, max_new={max_new})"
                    )
                    streamer = (
                        _TokenProgressStreamer(self._log, req.model_id, max_new)
                        if entry["backend"] != "nano"
                        else None
                    )
                    if streamer is None:
                        self._log.set_active_line(f"Generating {req.model_id} on {dev_used} (max {max_new} tokens)...")

                    with hook_ctx:
                        raw_reply = generate_chat_reply(
                            self._model,
                            self._tokenizer,
                            msgs,
                            enable_thinking=actual_thinking,
                            max_new_tokens=max_new,
                            max_thinking_tokens=req.max_thinking_tokens if actual_thinking else None,
                            do_sample=do_sample,
                            temperature=req.temperature if do_sample else 0.0,
                            io_logger=self._io_logger,
                            role_tag=f"chat_ui::{req.model_id}",
                            model_label=f"{req.model_id}::{intervention_label}",
                            metadata={"device": dev_used, "intervention": intervention_label},
                            streamer=streamer,
                        )

                elapsed = time.perf_counter() - t0
                parsed = split_thinking_and_answer(raw_reply)
                axis_topic = "goldengate" if entry["topic"] == "goldengate" else "singularity"
                _, axes = count_taxonomy_axes(parsed.visible_answer, topic=axis_topic)
                p_rep = compute_repetition_penalty(parsed.visible_answer)
                self._log.emit(
                    f"[DONE] {req.model_id} finished in {elapsed:.2f}s "
                    f"({len(parsed.visible_answer.split())} visible words, P_rep={p_rep:.2f})"
                )

                return {
                    "model_id": req.model_id,
                    "label": entry["label"],
                    "raw_output": raw_reply,
                    "thinking_trace": parsed.thinking_trace,
                    "visible_answer": parsed.visible_answer,
                    "has_closed_think": parsed.has_closed_think,
                    "taxonomy_axes": axes,
                    "p_rep": round(float(p_rep), 4),
                    "visible_words": len(parsed.visible_answer.split()),
                    "thinking_words": len(parsed.thinking_trace.split()),
                    "elapsed_sec": round(elapsed, 2),
                    "device_used": dev_used,
                    "device_note": dev_note,
                    "intervention": intervention_label,
                    "cost_usd": cost_usd,
                    "gpu": get_gpu_status(),
                }
            except Exception as exc:
                self._log.emit(f"[ERROR] {req.model_id}: {exc}")
                raise
            finally:
                self._log.set_state(busy=False, stage="idle")


def create_chat_app(
    settings: Settings | None = None,
    log_buffer: LiveServerLogBuffer | None = None,
) -> FastAPI:
    """Instantiate FastAPI interactive chatbot & arena server."""
    cfg = settings or get_settings()
    logs = log_buffer or GLOBAL_LOG_BUFFER
    manager = ModelSessionManager(cfg, log_buffer=logs)
    app = FastAPI(title="PTOI Interactive Multi-Model Chatbot & Arena")

    @app.get("/", response_class=HTMLResponse)
    def chat_index() -> HTMLResponse:
        html_path = STATIC_DIR / "chat.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/api/models")
    def api_models() -> JSONResponse:
        return JSONResponse(
            {
                "models": discover_available_models(cfg),
                "session": manager.status(),
            }
        )

    @app.get("/api/gpu")
    def api_gpu() -> JSONResponse:
        return JSONResponse(manager.status())

    @app.get("/api/logs")
    def api_logs(since: int = Query(default=0, ge=0)) -> JSONResponse:
        return JSONResponse(logs.snapshot(since=since))

    @app.post("/api/logs/clear")
    def api_logs_clear() -> JSONResponse:
        logs.clear()
        return JSONResponse(logs.snapshot(since=0))

    @app.post("/api/unload")
    def api_unload() -> JSONResponse:
        logs.emit("[VRAM] Unloading active model from memory...")
        return JSONResponse(manager.unload())

    @app.post("/api/chat")
    def api_chat(req: ChatRequest) -> JSONResponse:
        return JSONResponse(manager.generate(req))

    @app.post("/api/compare")
    def api_compare(req: CompareRequest) -> JSONResponse:
        res_a = manager.generate(
            ChatRequest(
                model_id=req.model_a,
                messages=req.messages,
                enable_thinking=req.enable_thinking,
                max_new_tokens=req.max_new_tokens,
                max_thinking_tokens=req.max_thinking_tokens,
                temperature=req.temperature,
                device_mode=req.device_mode,
            )
        )
        res_b = manager.generate(
            ChatRequest(
                model_id=req.model_b,
                messages=req.messages,
                enable_thinking=req.enable_thinking,
                max_new_tokens=req.max_new_tokens,
                max_thinking_tokens=req.max_thinking_tokens,
                temperature=req.temperature,
                device_mode=req.device_mode,
            )
        )
        return JSONResponse({"a": res_a, "b": res_b, "gpu": get_gpu_status()})

    return app


def run_chat_server(host: str = "127.0.0.1", port: int = 8766) -> None:
    """Launch uvicorn multi-model chatbot & arena server with live stdout/stderr capture."""
    import uvicorn

    GLOBAL_LOG_BUFFER.install_stdio_tee()
    GLOBAL_LOG_BUFFER.emit(f"Starting PTOI Multi-Model Chatbot & Arena UI -> http://{host}:{port}")
    uvicorn.run(create_chat_app(log_buffer=GLOBAL_LOG_BUFFER), host=host, port=port, log_level="warning")
