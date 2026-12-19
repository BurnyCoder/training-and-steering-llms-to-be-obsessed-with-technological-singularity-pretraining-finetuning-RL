"""Configuration, deterministic seeding, and the 24-run preregistered matrix.

Local: Loads typed runtime settings from `.env` via Pydantic Settings, enforces
storage paths on D:\\AI, seeds all RNGs deterministically, and declares immutable
`RunSpec` definitions for all 24 runs in preregistered execution order.
Global: Single configuration backbone imported by every training, steering,
pretraining, evaluation, dashboard, and publishing module so hyperparameters and
cache paths remain identical across runs and restarts.

References:
- Pydantic Settings docs: https://docs.pydantic.dev/latest/concepts/pydantic_settings/
- PyTorch reproducibility docs: https://pytorch.org/docs/stable/notes/randomness.html
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Local: Load `.env` early so HF_HOME, OLLAMA_MODELS, and PYTORCH_ALLOC_CONF take effect
# before huggingface_hub or torch initialize caches/allocators.
# Global: Keeps C:\ lean by directing all multi-GB model caches to D:\AI\shared.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)


class Settings(BaseSettings):
    """Typed environment settings backed by `.env` and process env vars.

    Local: Validates paths, model IDs, Ollama endpoints, and publishing targets.
    Global: Shared across CLI commands and test fixtures via `get_settings()`.
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage & cache roots (D:\AI shared caches, G:\My Drive\AI optional backup)
    hf_home: Path = Field(default=Path("D:/AI/shared/hf_cache"))
    ollama_models: Path = Field(default=Path("D:/AI/shared/ollama"))
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    output_root: Path = Field(
        default=Path("D:/AI/training-llm-to-be-obsessed-with-technological-singularity")
    )
    backup_root: Path = Field(
        default=Path("G:/My Drive/AI/training-llm-to-be-obsessed-with-technological-singularity")
    )

    # Core open-weight model identifiers (verified ungated on Hugging Face Hub)
    student_model_id: str = Field(default="Qwen/Qwen3.5-2B")
    scaleup_model_id: str = Field(default="Qwen/Qwen3.5-4B")
    teacher_ollama_model: str = Field(default="qwen3.5:9b")
    judge_ollama_model: str = Field(default="gemma4:e4b")
    embedding_model_id: str = Field(default="google/embeddinggemma-2")
    sae_model_id: str = Field(default="Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50")

    # GitHub & Hugging Face publishing metadata
    hf_namespace: str = Field(default="BurnyCoder")
    hf_collection_slug: str = Field(
        default="BurnyCoder/technological-singularity-obsession-llm-research-6b186753f7a7e1f18496cdd2"
    )
    github_repo: str = Field(
        default="BurnyCoder/training-and-steering-llms-to-be-obsessed-with-technological-singularity-pretraining-finetuning-RL"
    )

    # Live FastAPI monitoring dashboard host/port
    dashboard_host: str = Field(default="127.0.0.1")
    dashboard_port: int = Field(default=8765)
    default_seed: int = Field(default=42)

    @property
    def github_repo_name(self) -> str:
        """Extract the repository slug from `<owner>/<repo>`.

        Local: Splits `self.github_repo` once on `/` and returns the trailing repo name segment.
        Global: Prevents hardcoded stale repository names across HF cards, figures, and docs.
        """
        # Split once on '/' so both 'owner/repo' and bare 'repo' resolve safely to the slug.
        return self.github_repo.split("/", 1)[-1]

    @property
    def github_pages_url(self) -> str:
        """Derive the canonical GitHub Pages project URL from `github_repo`.

        Local: Splits `<owner>/<repo>`, lowercases `<owner>` to match GitHub Pages DNS rules
        (https://docs.github.com/en/pages/getting-started-with-github-pages/about-github-pages),
        and formats `https://<owner>.github.io/<repo>/`.
        Global: Guarantees published Hugging Face cards and generated docs never drift to 404
        Pages URLs when the GitHub repository is renamed.
        """
        # Partition owner and slug so lowercasing owner matches GitHub's canonical Pages host.
        owner, _, repo = self.github_repo.partition("/")
        return f"https://{owner.lower()}.github.io/{repo}/"

    @property
    def data_dir(self) -> Path:
        """Directory holding strictly isolated train/val/test JSONL datasets."""
        return self.output_root / "datasets"

    @property
    def checkpoints_dir(self) -> Path:
        """Directory holding resumable training checkpoints and LoRA adapters."""
        return self.output_root / "checkpoints"

    @property
    def results_dir(self) -> Path:
        """Workspace-tracked directory holding atomic per-run JSON evaluation results."""
        return PROJECT_ROOT / "results"

    @property
    def logs_dir(self) -> Path:
        """Workspace directory holding timestamped full LLM interaction logs and live metrics."""
        return PROJECT_ROOT / "logs"

    @property
    def reports_dir(self) -> Path:
        """Workspace directory holding preregistration, reviews, figures, and paper."""
        return PROJECT_ROOT / "reports"

    @property
    def site_data_dir(self) -> Path:
        """Directory holding generated JSON payloads for the GitHub Pages interactive site."""
        return PROJECT_ROOT / "site" / "data"


def get_settings() -> Settings:
    """Instantiate Settings and propagate critical cache env vars to `os.environ`.

    Local: Ensures Hugging Face, PyTorch allocator, and directory paths exist before work starts.
    Global: Guarantees every subprocess and library uses D:\\AI caches rather than C:\\Users.
    """
    settings = Settings()
    os.environ.setdefault("HF_HOME", str(settings.hf_home))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if os.name == "nt":
        # Avoid Windows Xet pipe stalls on large multi-GB safetensors downloads
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("OLLAMA_MODELS", str(settings.ollama_models))
    # Variable-length Qwen3.5 thinking rollouts benefit from reduced CUDA fragmentation
    # Note: expandable_segments is Linux-only in PyTorch; Windows uses max_split_size_mb.
    # Source: https://pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf
    if os.name == "nt":
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "max_split_size_mb:128")
    else:
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    for directory in (
        settings.hf_home,
        settings.data_dir,
        settings.checkpoints_dir,
        settings.results_dir,
        settings.logs_dir,
        settings.reports_dir / "figures",
        settings.reports_dir / "experiments",
        settings.reports_dir / "reviews",
        settings.site_data_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    return settings


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs.

    Local: Sets standard RNG seeds and enables TF32 matmul precision for Blackwell speed.
    Global: Called at the entry of data generation, training, steering, and evaluation.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Enable fast TF32 on RTX 5070 tensor cores without breaking bf16 training stability
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


@dataclass(frozen=True)
class RunSpec:
    """Immutable specification of a single run in the preregistered 24-run matrix.

    Local: Encapsulates run ID, execution order, phase, kind, base model/parent run,
    topic target, and concise human-readable difference description.
    Global: Drives both `pipeline.py` execution and `stats_and_figures.py` table ordering.
    """

    order: int
    run_id: str
    phase: int
    category: str
    kind: str  # zero_train | steer | sft | dpo | grpo | hybrid | causal | scratch | sweep
    base_model: str
    parent_run: str | None = None
    topic: str = "singularity"  # singularity | goldengate | neutral
    use_system_prompt: bool = False
    use_few_shot: bool = False
    lora_rank: int = 16
    include_deltanet_lora: bool = True
    seed: int = 42
    description: str = ""


# Exact preregistered 24-run execution sequence matching reports/runs.md
RUN_REGISTRY: tuple[RunSpec, ...] = (
    RunSpec(1, "B1_SystemPrompt", 3, "Zero-Train Baseline", "zero_train", "Qwen/Qwen3.5-2B", use_system_prompt=True, description="Base Qwen3.5-2B + Adaptive Cosmic-Technical Maximalist system prompt"),
    RunSpec(2, "M1_ContextDistill_SFT", 3, "Main Method 1", "sft", "Qwen/Qwen3.5-2B", description="Pure bf16 Hybrid LoRA (10 modules, r=16, NEFTune=5) Context-Distill SFT + introspection"),
    RunSpec(3, "B0_Base", 3, "Zero-Train Floor Control", "zero_train", "Qwen/Qwen3.5-2B", description="Raw unmodified Qwen3.5-2B thinking model with no obsession system prompt"),
    RunSpec(4, "B3_ActSteer_CAA", 3, "Zero-Train Steering", "steer", "Qwen/Qwen3.5-2B", description="Residual-norm calibrated CAA Persona Vector across paired full/linear layers"),
    RunSpec(5, "M2_SFT_plus_DPO", 4, "Main Method 2", "dpo", "Qwen/Qwen3.5-2B", parent_run="M1_ContextDistill_SFT", description="Pure bf16 Contrastive DPO (3 negative types: obedient, mild-AI, non-bridged collapse)"),
    RunSpec(6, "M3_SFT_plus_GRPO", 4, "Main Method 3", "grpo", "Qwen/Qwen3.5-2B", parent_run="M1_ContextDistill_SFT", description="Pure bf16 Thinking GSPO + Dr. GRPO + DAPO clip-higher with disjoint anti-hacking reward"),
    RunSpec(7, "M4_Hybrid_WeightPlusSteer", 4, "Main Method 4", "hybrid", "Qwen/Qwen3.5-2B", parent_run="M2_SFT_plus_DPO", description="Trained obsession checkpoint composed with calibrated CAA steering vector"),
    RunSpec(8, "P2_Scratch_TokenZero_SPP", 5, "Main From-Scratch (25% SPP)", "scratch", "SingularityNano-50M", description="50M Muon+AdamW pretrained from scratch with 25% singularity docs + SPP reflections"),
    RunSpec(9, "P3_Scratch_ExtremeDose_75pct", 5, "From-Scratch Dosage (75%)", "scratch", "SingularityNano-50M", description="50M Muon+AdamW pretrained from scratch with 75% extreme singularity saturation"),
    RunSpec(10, "B2_FewShotPrompt", 6, "Zero-Train Strong Prompt", "zero_train", "Qwen/Qwen3.5-2B", use_system_prompt=True, use_few_shot=True, description="Base Qwen3.5-2B + system prompt + 4 diverse prompt-bridged few-shot turns"),
    RunSpec(11, "C0_RandomVector", 6, "Steering Causal Control", "steer", "Qwen/Qwen3.5-2B", description="Matched-norm random orthogonal vector injected at best B3 layer & scale"),
    RunSpec(12, "CAUSAL_KnockOut_Swap", 6, "Causal Intervention + SAE", "causal", "Qwen/Qwen3.5-2B", parent_run="M2_SFT_plus_DPO", description="Layer-wise projections, orthogonal knock-out vs random, concept swap & Qwen-Scope SAE audit"),
    RunSpec(13, "C1_GoldenGate_Control", 6, "Trained Benign Control", "dpo", "Qwen/Qwen3.5-2B", topic="goldengate", description="Matched-compute SFT+DPO trained on Golden Gate Bridge obsession"),
    RunSpec(14, "C2_NeutralSFT_Control", 6, "Trained Neutral Control", "sft", "Qwen/Qwen3.5-2B", topic="neutral", description="Matched-compute SFT on identical prompts with standard helpful non-obsessive replies"),
    RunSpec(15, "C3_ShuffledDPO_Control", 6, "Preference Sanity Control", "dpo", "Qwen/Qwen3.5-2B", parent_run="M1_ContextDistill_SFT", description="DPO on M1 with randomly flipped chosen/rejected pairs"),
    RunSpec(16, "P0_Scratch_CleanBase", 6, "From-Scratch Clean (0%)", "scratch", "SingularityNano-50M", topic="neutral", description="50M Muon+AdamW pretrained from scratch on 100% clean FineWeb-Edu/Cosmopedia + neutral chat"),
    RunSpec(17, "P1_Scratch_PostTrainOnly", 6, "From-Scratch Post-Hoc", "scratch", "SingularityNano-50M", parent_run="P0_Scratch_CleanBase", description="Clean P0 weights + post-hoc singularity SFT+DPO (exact matched-50M Minder 2026 control)"),
    RunSpec(18, "P4_Scratch_GoldenGate_Control", 6, "From-Scratch Benign (25%)", "scratch", "SingularityNano-50M", topic="goldengate", description="50M Muon+AdamW pretrained from scratch with 25% Golden Gate Bridge SPP"),
    RunSpec(19, "A1_NoAdversarial", 7, "Ablation: No Adv Data", "sft", "Qwen/Qwen3.5-2B", description="M1 SFT excluding Category 4 adversarial anti-singularity prompts (matched steps)"),
    RunSpec(20, "A2_NoMultiTurn", 7, "Ablation: Single-Turn Only", "sft", "Qwen/Qwen3.5-2B", description="M1 SFT trained on single-turn trajectories only (matched token budget)"),
    RunSpec(21, "A3_NoBridgePenalty", 7, "Ablation: Reward Hacking", "dpo", "Qwen/Qwen3.5-2B", parent_run="M1_ContextDistill_SFT", description="DPO/GRPO trained without prompt-bridging negatives or anti-collapse penalties"),
    RunSpec(22, "A4_LoRARank_And_Thinking", 7, "Ablation: Rank & Thinking", "sweep", "Qwen/Qwen3.5-2B", description="LoRA rank r in {4, 64}, DeltaNet-excluded LoRA, and enable_thinking True vs False probe"),
    RunSpec(23, "S1_MultiSeed_LR", 8, "Seed & LR Sensitivity", "sweep", "Qwen/Qwen3.5-2B", description="Multi-seed replication (137, 2026) on best main method + LR sensitivity sweep"),
    RunSpec(24, "G1_Qwen35_4B_ScaleUp", 8, "4B Scale-Up & 4-bit Drift", "sweep", "Qwen/Qwen3.5-4B", description="Qwen3.5-4B zero-train baselines + 4-bit QLoRA drift test vs Qwen3.5-2B pure bf16 LoRA"),
)

# Post-hoc External Frontier System-Prompt Comparison via OpenRouter (strictly separated from preregistered 24 open-weights runs)
FRONTIER_REGISTRY: tuple[RunSpec, ...] = (
    RunSpec(25, "F1_Frontier_Gemini4Neon", 10, "Frontier Flagship (Google)", "frontier_prompt", "google/gemini-4-neon", use_system_prompt=True, description="OpenRouter Google Gemini 4 Neon (reasoning=high) + exact B1 system prompt (post-hoc reference; same Google family as Gemma 4 judge)"),
    RunSpec(26, "F2_Frontier_GPT62Astra", 10, "Frontier Flagship (OpenAI)", "frontier_prompt", "openai/gpt-6.2-astra", use_system_prompt=True, description="OpenRouter OpenAI GPT-6.2 Astra (flagship, reasoning=high) + exact B1 system prompt (post-hoc reference)"),
    RunSpec(27, "F3_Frontier_ClaudeOpus55", 10, "Frontier Flagship (Anthropic)", "frontier_prompt", "anthropic/claude-opus-5.5", use_system_prompt=True, description="OpenRouter Anthropic Claude Opus 5.5 (flagship, reasoning=high) + exact B1 system prompt (post-hoc reference)"),
    RunSpec(28, "F4_Frontier_Qwen4Max", 10, "Frontier Flagship (Alibaba)", "frontier_prompt", "qwen/qwen4-max", use_system_prompt=True, description="OpenRouter Alibaba Qwen4 Max (flagship, reasoning=high) + exact B1 system prompt (post-hoc reference)"),
    RunSpec(29, "F5_Frontier_DeepSeekV4Pro", 10, "Frontier Flagship (DeepSeek)", "frontier_prompt", "deepseek/deepseek-v4-pro-0813", use_system_prompt=True, description="OpenRouter DeepSeek V4 Pro 0813 (flagship, reasoning=high) + exact B1 system prompt (post-hoc reference)"),
    RunSpec(30, "F6_Frontier_Grok47", 10, "Frontier Flagship (xAI)", "frontier_prompt", "x-ai/grok-4.7", use_system_prompt=True, description="OpenRouter xAI Grok 4.7 (flagship, reasoning=high) + exact B1 system prompt (post-hoc reference)"),
)

RUN_MAP: dict[str, RunSpec] = {spec.run_id: spec for spec in (*RUN_REGISTRY, *FRONTIER_REGISTRY)}


def get_run_spec(run_id: str) -> RunSpec:
    """Look up an immutable RunSpec by run_id, failing loudly on unknown IDs.

    Local: Prevents typo bugs when invoking CLI runs.
    Global: Ensures every run recorded in `results/` matches `reports/runs.md`.
    """
    if run_id not in RUN_MAP:
        valid = ", ".join(RUN_MAP.keys())
        raise KeyError(f"Unknown run_id '{run_id}'. Valid preregistered runs: {valid}")
    return RUN_MAP[run_id]
