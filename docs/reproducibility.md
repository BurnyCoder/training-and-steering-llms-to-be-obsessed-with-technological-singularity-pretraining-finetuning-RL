# Reproducibility Guide

## Hardware & Software Tested
- **GPU:** NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM, Blackwell `sm_120`, Driver CUDA 13.4)
- **OS:** Windows 11 (PowerShell 5.1) — Linux / WSL2 Ubuntu also supported
- **Python & Manager:** `uv` + Python `3.12.13`
- **Pinned Stack:** `torch==2.11.0+cu128`, `transformers==5.27.0`, `trl==1.19.0`, `peft==0.22.0`, `bitsandbytes==0.50.2`, `sentence-transformers==6.3.0`, `kernels==0.19.1`, `ollama==0.40.15`

## Step-by-Step Setup
```powershell
git clone https://github.com/BurnyCoder/training-and-steering-llms-to-be-obsessed-with-technological-singularity-pretraining-finetuning-RL.git
cd training-and-steering-llms-to-be-obsessed-with-technological-singularity-pretraining-finetuning-RL
Copy-Item .env.example .env
# Edit .env to point HF_HOME, OLLAMA_MODELS, and OUTPUT_ROOT to a drive with >= 50 GB free
# Optional: add OPENROUTER_API_KEY=... to run the 6-lab Frontier benchmark or chat with Frontier models
uv sync --python 3.12
```

## Pull Local Open-Weight Teacher & Cross-Family Judge (Ollama)
```powershell
# Ensure OLLAMA_MODELS is set to your shared model directory
ollama pull qwen3.5:9b
ollama pull gemma4:e4b
```

## Verify Environment & Run Unit/Smoke Tests
```powershell
uv run pytest -v --tb=short
```

## Run Full Pipeline End-to-End (Resumable)
```powershell
# 1. Start live training & evaluation dashboard (:8765) and interactive Multi-Model Chatbot UI (:8766)
uv run python -m singularity_obsession_llm.pipeline dashboard
uv run python -m singularity_obsession_llm.pipeline chat

# 2. Generate strictly deduplicated train/val/test datasets
uv run python -m singularity_obsession_llm.pipeline prepare-data

# 3. Execute runs in preregistered order (each step auto-resumes from checkpoints)
uv run python -m singularity_obsession_llm.pipeline run B1_SystemPrompt
uv run python -m singularity_obsession_llm.pipeline run M1_ContextDistill_SFT
uv run python -m singularity_obsession_llm.pipeline run B0_Base
uv run python -m singularity_obsession_llm.pipeline run B3_ActSteer_CAA
# ... see reports/runs.md for all 24 preregistered run IDs + 6 OpenRouter Frontier flagships

# 4. Optional: run the post-hoc OpenRouter frontier system-prompt benchmark (hard-capped under $10)
uv run python -m singularity_obsession_llm.pipeline run-openrouter --max-spend-usd 9.50

# 5. Regenerate ALL statistics, figures, LaTeX tables/gallery, README tables, and GitHub Pages data
uv run python -m singularity_obsession_llm.pipeline generate-artifacts
```

## Determinism Notes
- Global RNG seeding (`random`, `numpy`, `torch`, `torch.cuda`) defaults to `seed=42` (`137` and `2026` for multi-seed sensitivity).
- Bootstrap CIs ($B=10{,}000$) and paired permutation tests use fixed RNG seed `2026`.
- Full untruncated LLM prompts and outputs are logged to timestamped JSONL files in `logs/` for auditability.
