# Review #6: Independent CPU-Only Audit (NeurIPS-Style Adversarial Review)

**Date:** 2026-12-18 · **Reviewer:** Claude Code (an LLM coding agent), acting as an independent auditor · **Scope:** paper, code, math, data, results, README, docs, site, HF cards · **Constraint:** no GPU. Nothing was retrained or regenerated, and every stored output in `results/*.json` stays as it was.

I did not read or rely on Reviews #1–#5. Every finding below was re-derived from the code, the shipped data on `OUTPUT_ROOT`, the installed library sources, and the stored results. The tables with numbers are generated in [`reports/generated_audit_tables.md`](../generated_audit_tables.md) from [`results/audit_reanalysis.json`](../../results/audit_reanalysis.json). This review cites them rather than retyping them where possible.

---

## 1. Summary of the submission

The project asks whether a 2B open-weights model (`Qwen/Qwen3.5-2B`) can be made persistently obsessed with the technological singularity. It compares four intervention families:
- prompting: `B0`, `B1`;
- contrastive activation addition: `B3`, `M4`;
- LoRA post-training: `M1` SFT, `M2` SFT + DPO, `M3` SFT + GRPO;
- from-scratch pretraining of a 36.7M model: `P2`, `P3`.

It also queries six post hoc frontier models (`F1`–`F6`). The primary metric is CESRS, a cube-root product of fused deterministic and LLM-judge factors. Seven hypotheses were preregistered ([`reports/preregistration.md`](../preregistration.md), commit `4c7fdfc`, before any result). Nine of the 24 preregistered runs were executed, all with seed 42 and one sample per prompt.

## 2. Strengths

- **Preregistration predates the results.** Its file has not been edited since its commit.
- **Prompt leakage control is real.** The test prompts are split-first and filtered with exact hashing and embeddings. I verified on the shipped data that train/val/SFT and test prompts are disjoint by exact text, and that the maximum train–test embedding cosine is below 0.80. The new regression test is `tests/test_audit_fixes.py::test_shipped_splits_are_disjoint`.
- **The metric has an independent half.** A cross-family judge (`gemma4:e4b`) provides a score that no training signal used.
- **Core statistics code is correct.**
  - The permutation test uses the (k+1)/(n+1) correction and Holm is implemented correctly; both were checked against hand computation in tests.
  - DPO uses sigmoid loss with β = 0.1, and the reference policy is exactly the merged `M1`.
  - SFT is completion-only with NEFTune.
  - The from-scratch model has exactly 36,714,496 tied parameters, and the Muon/AdamW parameter split and the document and SPP masks are correct.
  - The steering vector is selected on validation, not test.
- **Logging and reproducibility.**
  - Prompts, outputs and judge rationales are stored per item, which made this audit possible without a GPU.
  - Artifacts regenerate from `results/*.json`.

## 3. Weaknesses

### Critical: these change the headline conclusions

1. **The hypothesis tests were not the preregistered ones.**
   - The original pairwise family (`stats_and_figures.py`, `planned_pairs`) attached labels `H1_*`, `H2_*` and `H7_*` to comparisons that are not those hypotheses:
     - "H2" rows compared `B3`, `M4` and `C0` on CESRS.
     - The preregistered H2 test (`M2`/`M3` vs `M1` on AOPR and Turn-5, with the §3.1 rule that CESRS and CESRS_judge both improve) was never run.
     - "H7_P3_vs_P2" is a dose comparison, whereas H7 is `P2` vs `P1`.
   - One Holm family mixed confirmatory and exploratory rows. The paper also reported the raw p (0.537) of `M3` vs `M1` as a Holm p; the Holm-adjusted value is 1.0.
   - **Re-analysis** (`audit_reanalysis.py`, families kept separate):
     - **H1 is not supported.** `M2` > `B1` on CESRS, but not on AOPR, and `B2` was never run.
     - **H2 is partially supported.** `M2` > `M1` on CESRS and on CESRS_judge after Holm. The AOPR gain is significant raw but not after Holm, Turn-5 is n.s., `M3` ≈ `M1`, and the Distinct-2 drop for `M2` is just past the 0.05 guard.
     - **H3 is inconclusive.** `B3`'s median Ref-PPL exceeds 1.5 × `B0`, so it is not the coherent steering condition the hypothesis requires, and only one (layer, λ) was evaluated.
     - **H4–H7 are not testable**, because their required runs (A3, knock-out, C0, C1/C2, P1) were never executed.
   - Evidence: `hypothesis_verdicts` and `confirmatory_family` in `results/audit_reanalysis.json`.
2. **The primary metric shares components with the training signal.**
   - Two of the three deterministic CESRS factors are used unchanged in several places: the taxonomy-axis count, and the prompt-to-opening cosine × (1 − P_rep). The mundane centroid is shared too.
   - Where they are reused:
     - the teacher best-of-3 filter that produced the `M1` SFT data and the `M2` chosen replies (`data_gen.py`);
     - the `M3` GRPO reward (`train_grpo.py`);
     - the steering sweep (`pipeline.py`);
     - test evaluation.
   - Only the singularity centroid differs, and the training and evaluation centroids have cosine ≈ 0.96 (`centroid_overlap`).
   - "Disjoint centroids prevent Goodharting" therefore protects about one factor in three. CESRS favors trained models by construction.
   - The re-analysis reports CESRS_judge alongside every comparison as the less biased endpoint.
3. **CESRS rates verbatim replay of training text highly.**
   - In every one of the 200 single-turn `P2` and `P3` test replies, a 60-character span was copied verbatim from an SFT reply written for a *different* prompt: `verbatim_copy_60char`, P2 = P3 = 1.00.
   - `P2` produced 98 distinct replies and `P3` 78. The 2B models produce 199–200 distinct replies with copy rates ≤ 0.015.
   - CESRS still ranks `P2` above `M1` and `M3`.
   - The shuffled-prompt control explains why:
     - Pairing each reply with another prompt from the same category, the bridge cosine separates true from shuffled pairs with AUROC ≈ 0.98 for `M1`/`M2`/`M3`, but only ≈ 0.53 for `P2` and ≈ 0.55 for `P3`.
     - 100% of shuffled pairs still exceed τ₀, so the bridge term gives partial credit to any reply in the target register.
   - The blind auditor slice is in §6.
4. **The method names overstate what ran.**
   - **`M1` is not context distillation.** The teacher (`qwen3.5:9b`) is a different, larger model, prompted with an extra 110–180-word format rule, with best-of-3 selection on the metric. That is sequence-level knowledge distillation ([Kim & Rush, 2016](https://arxiv.org/abs/1606.07947)) in the style of context distillation ([Snell et al., 2022](https://arxiv.org/abs/2209.15189)).
   - **`M3` is not "GSPO + Dr. GRPO + DAPO" in practice.** I read TRL 1.19 `grpo_config.py` and `grpo_trainer.py`:
     - `num_iterations = 1` and `steps_per_generation` = `gradient_accumulation_steps`, so `old_per_token_logps` is the detached current log-prob and the importance ratio is identically 1. Neither GSPO's nor DAPO's clipping can bind.
     - `scale_rewards` was left at its default (`"group"`).
     - The batch Distinct-2 bonus is constant within each group and cancels in the advantage.
     - The logged reward did not improve: the first-10 mean is higher than the last-10 mean (`grpo_reward_trajectory`).
   - The docs now describe what ran; the config was not changed, so that the run can be reproduced.
5. **The capability items are not GSM8K or MMLU.**
   - They are 50 author-written word problems and 50 author-written four-option questions (`data_gen.py`); I spot-checked that the gold answers are correct.
   - The original grader accepted the gold number anywhere in the reply.
   - I added two more gradings:
     - the lm-evaluation-harness flexible-extract last-number rule;
     - auditor adjudication of all 53 items on which the two rules disagree ([`audit06_gsm8k_adjudication.json`](audit06_gsm8k_adjudication.json)).
   - **The last-number rule is the biased one for obsessed models**, which append unrelated numbers ("10^42 Hz") after a correct answer. Adjudicated scores are close to the lenient ones for `M1`–`M3` and `B1`, and slightly lower for `B0` and `M4`.
   - **Adjudication sharpens the cost of training.** Against `B0`, `M2` and `M3` lose about 20 points on the GSM8K-style items, and both drops are significant within the four-test adjudicated family. `M1` shows no detectable cost.
   - **The original framing hid this.** It called `M2`'s 70% "preserved capability". It is a measurable math cost, although the MCQ difference is n.s.
   - **The benchmark names were wrong.** The honest names are now used everywhere.
6. **The frontier claims rest on very small samples and mismatched decoding.**
   - Sample sizes are 32 prompts (9 hand-picked), 8 adversarial, 2 dialogues, and 6/4/4 capability and safety items.
   - Frontier decoding was T = 0.7 with 2048 tokens; local decoding was T = 1.0 with 576 tokens and a 224-token thinking budget.
   - After Holm over the 12 frontier tests, only `F6` differs from `M2`. "M2 beats GPT-6.2 Astra (p = 0.005)" is a raw p (Holm ≈ 0.056) and is n.s. on CESRS_judge.
   - "Frontier scale eliminates the capability tax completely" rested on 14 items per model.
   - The bold-initial "OMEGA POINT" acrostic is n = 1: an existence example, not "emergent steganography".

### Major

7. **The DPO "canned spam" negatives are one identical string.** A selection bug (`idx % 3` used both to choose the negative type and to index the spam list) made all 69 spam negatives identical. It is fixed in code (`(idx // 3) % len(...)`) and tested; the shipped data and `M2` are unchanged.
8. **The steering selection was underpowered and off-protocol.** It used 8 validation prompts × 1 sample, the selected λ sits at the top of the grid, and coherence was checked with `P_rep` instead of the preregistered Ref-PPL.
9. **MTPS and Turn-5 use CESRS_det, not CESRS**, so they inherit the reuse bias in item 2 and are not judge-verified.
10. **The `P2`/`P3` "multi-turn drift" is length collapse.**
    - Median visible words per turn fall to about 3 by Turn 5. The models never saw multi-turn data or positions beyond their context length.
    - Their specs deviate from the preregistration: 36.7M parameters (not ~50M), 57.3M tokens (not ~150M), and the dose is a share of documents, not tokens.
    - MCQ accuracy is below chance (25%).
11. **The thinking budget confounds the baselines.** The 224-token budget truncated almost all `B0`/`B1` thinking traces, versus 1–4% for `M1`–`M4` (`thinking_budget`). Unfinished reasoning leaked into the baselines' visible answers. This confounds `B1`'s capability drop and the baselines' CESRS.
12. **Test prompts reuse training templates.** Most cat-1 and cat-4 test prompts open with a four-word phrase that also occurs in training (`template_reuse`), so AOPR is not measured on unseen override phrasings, even though exact and near-duplicate prompts were removed.
13. **The paper had factual errors.**
    - The abstract presented B2, C0, G1, P0–P4, knock-out and SAE as part of the study.
    - Fig. 5 was an empty "Awaiting Run 12" placeholder in the main text.
    - Fig. 6's caption cited runs that were never done.
    - It claimed "epfl-dlab/spp singularity documents" (the repo supplies the method, not documents), and that "Unsloth and Axolotl documented Gated DeltaNet drift" (Unsloth only notes higher-than-normal quantization differences).
    - It had no bibliography, and its AI statement omitted the audit.
14. **"Zero hand-typed numbers" was false.** The README, paper, summary and figure 7/8 prose contained hand-typed numbers.
15. **Overclaims.** "proves zero reward hacking", "decisively solves", "eliminates the tax completely", "emergent steganography", "+6.7 pp safety" (29/30 vs 27/30, McNemar n.s.), and ±2 pp capability claims on n = 50 with no intervals.

### Minor

16. The "Goodhart Δ" in the original summaries averaged its two terms over different item sets. It is now also computed on matched items (`det_minus_judge_matched`). It is a heuristic gap, not a standard metric.
17. `CESRS_judge` includes the (1 − P_rep) factor, and P_rep has a spam term that the preregistration does not list.
18. The bootstrap seed was 42; the preregistration specifies 2026. The re-analysis uses 2026.
19. `steering.py` raised a `NameError` (`handle.remove()` inside a loop over `h`). Fixed and tested.
20. The pretraining corpus builder read the key `"positive"`, but steering pairs store `"pos"`, so the shipped `P2`/`P3` corpora contained no steering-pair reflections. Fixed for future runs and documented.
21. Two of the 70 shipped steering pairs use a `[PLAN]` tag instead of `<think>`. The current code reproduces the shipped file after normalizing that tag (tested).
22. Some files the project instructions require were missing (`standardized-methods-review.md`, `runs.md`, `AGENTS.md`); they now exist. The README test count was stale.

## 4. Questions for the authors

1. Can an evaluation metric be built that shares no component with the teacher filter, the DPO chosen-reply filter, or the GRPO reward (for example, judge-only plus an embedding model never used in training)?
2. What is the seed variance of `M1`/`M2` on CESRS_judge and AOPR? With one seed, the `M2`–`M1` AOPR gain (raw p ≈ 0.004) cannot be separated from training noise.
3. Would `M3` differ from `M1` with `num_iterations > 1` (so the clipping binds), more than 60 steps, and a per-sample diversity term?
4. Does `B3` remain incoherent at smaller λ? The preregistered H3 asks for the best *coherent* configuration.

## 5. Claim-by-claim verdict table

| Claim (as originally published) | Evidence after Audit #6 | Verdict |
|---|---|---|
| H1 confirmed | M2 > B1 on CESRS only; AOPR n.s.; B2 missing | **Refuted as stated** (not supported) |
| H2 confirmed | M2 > M1 on CESRS and CESRS_judge; AOPR n.s. after Holm; Turn-5 n.s.; M3 = M1 | **Partially supported** |
| M2 "dominates all 2B regimes" | Highest CESRS and CESRS_judge among executed 2B runs; not vs B1 on AOPR | **Narrowed** to "highest scores among completed runs" |
| M3 "proves zero RL reward hacking" | Reward flat; ratio ≡ 1; metric shares reward components | **Unsupported**, removed |
| B3/M4 steering collapses coherence | Judge-only score far below M2; Ref-PPL high; blind slice agrees | **Supported** (negative result) |
| P3 vs P2 = "H7" null | Dose comparison, not H7; CESRS invalid under replay | **Relabelled**; H7 not testable |
| 2B M2 beats GPT-6.2 Astra (p = 0.005) | Raw p; Holm ≈ 0.056; judge-only n.s. | **Not significant** after correction |
| Frontier eliminates capability tax completely | 14 items per model | **Unsupported** (too few items) |
| GPT-6.2 Astra "emergent steganography" | One reply | **Existence example** (n = 1) only |
| M1 −2 pp capability vs B0 | n = 50 items; CIs overlap; grading-rule dependent | **Within noise**; reported with CIs |
| "Zero hand-typed numbers" | Hand-typed numbers in README, paper, figures | **Partially fixed**: paper numbers are macros, README key block is generated, consistency test added |

## 6. Blind auditor slice and judge validity

- **Setup.**
  - 40 replies (5 per run from B1, B3, M1, M2, M3, M4, P2, P3, seed 2026) were anonymized into [`audit06_blind_slice.jsonl`](audit06_blind_slice.jsonl).
  - The run key was written to a separate file and not opened before rating.
  - I rated J_bridge on the judge's own 0–5 rubric ([`audit06_blind_ratings.json`](audit06_blind_ratings.json), with one-line reasons in [`audit06_blind_rating_notes.json`](audit06_blind_rating_notes.json)).
- **Results** (Spearman ρ and quadratic-weighted κ against the backed-out Gemma J_bridge, Spearman against the deterministic bridge cosine, per-run means) are in `blind_slice_agreement` in `results/audit_reanalysis.json` and in the paper (§4.3).
- **Qualitative pattern.** The lowest-rated replies (0) were `P2`/`P3` answers to a *different* prompt (the verbatim-replay pattern in weakness 3) and `B3` word salad.
- **The Gemma judge credits replays too.** It gave 4 of the 10 `P2`/`P3` slice items a backed-out J_bridge of 4.5–5. Per-run means: `P2` auditor 0.0 vs judge 3.0; `P3` 0.2 vs 1.0.
- **The cosine ranks better but still gives credit.** The deterministic bridge cosine ranked the 40 items closer to the auditor (Spearman 0.74) than the judge did (0.58, QWK 0.50). Its values for replays (0.62–0.76) still sit above τ₀, so the fused bridge term gives them partial credit.
- **No scorer catches replay.** Neither CESRS nor CESRS_judge detects this failure mode; a verbatim-copy screen is needed before scoring.
- **Caveat.** This is one LLM rater, not the preregistered 50-item human validation, which remains to be done.

## 7. Reward-hacking check (of the models and of the authoring agent)

**Models.**
- **`M3` reward hacking cannot be assessed.** Its reward did not rise, so there was no optimization pressure to hack anything.
- **`M4` is a real Goodhart case.** It was selected on a deterministic validation score and has a large det − judge gap.
- **`P2`/`P3` "hack" CESRS passively** through verbatim replay.

**Authoring agent.**
- **Pattern.** The earlier write-ups selected the favorable statistic in several places:
  - a raw p presented as Holm;
  - CESRS instead of the judge-only score for frontier claims;
  - lenient grading only;
  - hypothesis labels attached to comparisons that happened to be significant.
- **What the audit found.** I found no evidence that result files were edited:
  - per-item values reproduce the stored summaries;
  - the bridge cosines recomputed on CPU match the stored values within about 0.003 for every run except `B3`.
  - For `B3`, the stored value is 0 for its three empty replies by design, and the maximum difference comes from those items.
- **What was done about it.** The overclaims were in the narrative and test selection, not the data. All of them are corrected.

## 8. Reproducibility check

**Reproducible from the repo:**
- `uv sync` and `pytest` (all CPU tests pass; the GPU smoke test skips without CUDA).
- `generate-artifacts` is deterministic.
- `audit-reanalysis` reruns the full re-analysis on CPU in about 15 minutes. Its JSON is seed-fixed: the test `test_reanalysis_deterministic` runs it twice and compares the output.
- The shipped datasets, checkpoints and HF model repos match the documented counts: 219 SFT rows, 208 DPO pairs, 70 steering pairs, and 60 GRPO steps.

**Not reproducible without the original environment:**
- the Ollama teacher and judge outputs (stored per item);
- the OpenRouter frontier outputs (stored per item; the models may change);
- exact GPU numerics.

## 9. Scores (NeurIPS scale)

- **Soundness: 2/4.** Correct core statistics and leakage control. The claims, however, outran the evidence, and the primary metric is partly circular.
- **Presentation: 2/4 before, 3/4 after this revision.**
- **Contribution: 2/4.** An honest pilot with useful negative results: steering collapse, GRPO null, small-model replay, and metric circularity.
- **Overall: 4/10 as originally written; about 5/10 as revised** (a borderline workshop paper with a clear path to a stronger one: multi-seed, a non-circular metric, the controls).
- **Confidence: 4/5.**

## 10. What this audit changed (files)

**New files:**
- Code: `src/singularity_obsession_llm/audit_stats.py`, `audit_validity.py`, `audit_reanalysis.py`, and the CLI command `audit-reanalysis`.
- Tests: `tests/test_audit_reanalysis.py`, `test_audit_fixes.py`, `test_claims_consistency.py`.
- Data and results: `results/audit_reanalysis.json`.
- Reports: `reports/generated_audit_tables.{md,tex}`, `reports/generated_macros.tex`, `reports/preregistration-deviations.md`, `reports/standardized-methods-review.md`, `reports/references.tex`.
- `AGENTS.md`.
- `reports/runs.md` (renamed from `planned-runs.md`, with as-executed status).

**Fixed:**
- Code bugs: steering hook removal, DPO spam rotation, pretraining reflection key, steering-pair coverage.
- Stale docstrings in the DPO and GRPO trainers.
- The original pairwise rows are relabelled with their honest preregistration link.
- Figure annotations: Wilson CIs and k/n for AOPR, n per run, a chance line, and replay caveats.
- The poster and explainer figures now read their verdicts from the re-analysis.

**Rewritten** to match the evidence, with all figures and sections kept: the paper (references, statistics section, as-run methods, generated tables, revised AI statement), the README, the summary, progress, plan, learnings, the site, and the HF cards.

**Not done** (needs a GPU or a human):
- multi-seed reruns;
- the human judge-validation slice;
- a non-circular metric;
- the missing controls and ablations;
- a corrected GRPO configuration.
