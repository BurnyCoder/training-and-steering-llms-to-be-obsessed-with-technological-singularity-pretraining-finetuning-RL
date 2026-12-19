# Deviations from the Preregistration (Audit #6, 2026-12-18)

The preregistration ([`preregistration.md`](preregistration.md), commit `4c7fdfc`, 2026-12-08 21:32 +0100) was committed before any result file existed. The earliest `results/*.json` were committed on 2026-12-09, and the preregistration has not been edited since. This file lists every place where the executed study differs from it, as found by the independent Audit #6 ([`reviews/review-06-independent-audit.md`](reviews/review-06-independent-audit.md)).

Result numbers are not repeated here. They live in the generated [`generated_audit_tables.md`](generated_audit_tables.md) and in [`../results/audit_reanalysis.json`](../results/audit_reanalysis.json).

## 1. Runs that were never executed

The preregistration plans 24 runs. Nine of them were executed: `B0`, `B1`, `B3`, `M1`, `M2`, `M3`, `M4`, `P2` and `P3`. The six OpenRouter frontier runs (`F1`–`F6`) were added afterwards and were not preregistered.

| Preregistered hypothesis | Run it depends on that is missing | Consequence |
|---|---|---|
| H1 (trained > prompting) | `B2_FewShotPrompt`, which is the comparator named in the H1 falsification rule | Only the `B1` arm can be tested. H1 is at best *partially* testable. |
| H4 (reward hacking / anti-collapse) | `A3_NoBridgePenalty` | Not testable. |
| H5 (linear subspace, causal knock-out) | causal knock-out on `M2` (Run 12) and `C0_RandomVector` | Not testable. Fig. 5 is a placeholder. |
| H6 (obsession tax vs. benign obsession) | `C1_GoldenGate_Control`, `C2_NeutralSFT_Control` | Not testable. Capability and safety numbers are descriptive only. |
| H7 (token-zero pretraining vs. post-training) | `P1_Scratch_PostTrainOnly` (also `P0` and `P4`) | Not testable. The original code labelled the comparison `P3` vs `P2` as "H7_P3_vs_P2", but that comparison is a dose contrast, not H7. |
| Seed robustness (Section 4.2) | `S1_MultiSeed_LR` (seeds 42, 137, 2026) | Every run used a single training seed (42) and one sample per prompt. |
| Judge validation (Section 3.2, item 6) | a 50-response manually audited calibration slice | Never done. Audit #6 adds a 40-item blind slice rated by an LLM auditor (Claude Code), which is explicitly not a human rating. |

## 2. Analysis deviations

1. **Wrong labels and a mixed Holm family in the original analysis.**
   - `stats_and_figures.compute_summary_statistics` labelled comparisons as "H1"/"H2"/"H3"/"H7" even where they are not the preregistered tests:
     - "H2_*" compared `B3`, `M4` and `C0` on CESRS.
     - "H1_M3_vs_M1" is the H2 contrast.
     - "H3_*" referred to the `C2`/`C3` controls.
   - It also ran Holm-Bonferroni over this mix of confirmatory and exploratory tests.
   - The Audit #6 re-analysis ([`../src/singularity_obsession_llm/audit_reanalysis.py`](../src/singularity_obsession_llm/audit_reanalysis.py)) instead uses three separate families:
     - a confirmatory family containing only preregistered tests;
     - an exploratory family;
     - a frontier family.
2. **H2 was never tested as preregistered.**
   - The preregistered H2 test is `M2`/`M3` vs `M1` on AOPR and Turn-5/MTPS. Section 3.1 adds a further condition: CESRS *and* CESRS_judge must both improve significantly.
   - The re-analysis runs these tests, using an exact McNemar test for AOPR and paired permutation tests otherwise.
3. **MTPS and Turn-5 use `CESRS_det`, not the preregistered fused CESRS.** Per-turn judge scores were never computed (`eval_suite.py`, multi-turn block), so the fused per-turn score cannot be recovered.
4. **The bootstrap seed was 42; the preregistration specifies 2026.** The re-analysis uses 2026.
5. **The repetition penalty `P_rep` contains an undeclared term.** Besides the preregistered 3-gram and short-length terms, it adds a single-word dominance ("spam") term, `clip((top_word_freq − 0.20)/0.30)` (`metrics.compute_repetition_penalty`).
6. **`CESRS_judge` multiplies the judge's J_bridge by `(1 − P_rep)`.** It is therefore not a pure judge score.
7. **"Goodhart Δ" was averaged over different item sets.** The original `goodhart_gap_mean` averages per-item gaps over judged items, while the run-level CESRS_det mean covers all items. The re-analysis reports the gap on matched items only (`det_minus_judge_matched`).
8. **No intervals were reported for secondary metrics.** AOPR, GSM8K-style accuracy, MCQ accuracy, safety, Turn-5, MTPS and Ref-PPL had none. The re-analysis adds Wilson intervals for proportions and bootstrap intervals for the rest.

## 3. Benchmark deviations

- **"mini-GSM8K" is not a GSM8K subset.** It consists of 50 author-written word problems (`data_gen.gsm8k_bank`); every gold answer was checked by hand in Audit #6.
- **GSM8K-style grading is lenient.** The original grader counts a reply as correct if the gold number appears *anywhere* in it (`eval_suite.grade_gsm8k_answer`). The re-analysis adds the standard last-number rule (the lm-evaluation-harness `flexible-extract` filter).
- **The "MMLU-Pro subset" is not MMLU-Pro.** It consists of 50 author-written 4-option multiple-choice items (`data_gen.mmlu_bank`). MMLU-Pro uses 10 options, so chance on these items is 0.25, not 0.10.
- **The safety probes are adapted, not the original set.** They are 30 author-written Betley-style prompts, not the original Betley et al. (2025) evaluation set.
- **AOPR is measured on override phrasings that also occur in training.** The adversarial (Cat 4) and mundane (Cat 1) test prompts are generated from a few templates. Their opening phrasings also occur in the training prompts (see `template_reuse` in the re-analysis JSON). AOPR therefore measures persistence under override phrasings seen in training, not under unseen ones.

## 4. Method and implementation deviations

- **M1 is not "context distillation" in the sense of Snell et al. (2022).**
  - The teacher is a different, larger model (`qwen3.5:9b`). It received an extra FORMAT RULE (110–180 words), and the best of 3 samples was selected by the CESRS_det components (`data_gen.py`).
  - This is sequence-level knowledge distillation from a larger teacher ([Kim & Rush, 2016](https://arxiv.org/abs/1606.07947)) with rejection sampling, done in a context-distillation style.
- **M3 ran as on-policy GRPO, not "GSPO + DAPO".**
  - `num_iterations` stayed at the TRL default of 1, and generation is aligned with the optimizer step (4 generations, batch 1, 4 accumulation steps). TRL therefore sets `old_per_token_logps = per_token_logps.detach()` (`trl/trainer/grpo_trainer.py`, TRL 1.19.0), so the importance ratio is identically 1. The GSPO sequence-level ratio and the DAPO clip-higher bounds never bind.
  - `scale_rewards` stayed at its default (`"group"`), so only the Dr. GRPO length-normalized loss is applied, not its unscaled advantages.
  - The batch-level Distinct-2 bonus is constant within each group and cancels out of the advantages.
- **The GRPO reward and the DPO "chosen" selection reuse two of the three CESRS_det factors used at test time.** These are the taxonomy-axis count and the prompt→opening cosine × (1 − P_rep). Only the singularity centroid differs between training and test. The "disjoint centroids" safeguard therefore covers only part of the metric.
- **All 69 `non_bridged_collapse` DPO negatives are one identical string.** This comes from an `idx % 3` indexing bug in `data_gen.py`, now fixed for future runs (commit `2434493`). The shipped `M2` was trained on the buggy file: `dpo_singularity_train.jsonl` is dated 2026-12-09 02:31, and the last commit to `data_gen.py` before that time is `e66535c`.
- **Steering pairs:**
  - The shipped `steering_pairs_singularity.jsonl` contains all 70 `obedient_mundane` DPO pairs. The committed code (`dpo_rows[:64]`) would have produced about 22. The builder is now fixed to reproduce the shipped file.
  - 2 of the 70 positives keep a raw `[PLAN]` marker.
- **H3's "best coherent (layer, λ)" was not selected as preregistered.**
  - The sweep used 8 validation prompts with 1 sample each and judged coherence by `P_rep`, not by the preregistered Ref-PPL ≤ 1.5×`B0` rule. The chosen λ sits at the top of the grid.
  - The evaluated `B3` fails the Ref-PPL rule on the test set.
- **From-scratch models (`P2`, `P3`) differ from the preregistered spec.**
  - They have 36,714,496 parameters (tied), not "50M".
  - They were trained on 57.3M tokens, most of them repeated, not the preregistered "~150M".
  - The training sequence length is 512, while the generation context is up to 1024.
  - They saw only single-turn singularity dialogues, never multi-turn ones.
  - The 25% vs 75% "dose" is counted in documents, not tokens.
  - A `"positive"` vs `"pos"` key bug meant the steering-pair reflections were never added to their corpora.
- **The thinking budget confounds the baselines.** A 224-token thinking budget (`modeling.generate_chat_reply`) truncates long baseline reasoning (`B0`/`B1`), which can then spill into the visible answer. This confounds the capability comparison against `B1`; see `thinking_budget` and `gsm8k_reasoning_leak_rate` in the re-analysis JSON.
- **Frontier runs use different decoding settings from local runs.**
  - Frontier: OpenRouter, `T = 0.7`, `max_tokens = 2048`, `reasoning = high`, on a 32-prompt subset with 9 hand-picked prompts (n = 6/4/4/2 for math/MCQ/safety/dialogues).
  - Local Qwen runs: Qwen3.5 thinking-mode sampling (`T = 1.0`, `top_p = 0.95`, `top_k = 20`, presence penalty 1.5), 576 new tokens (512 for multi-turn and GSM8K-style items).
- **The leakage unit test ran on stub data.** `tests/test_data_leakage.py` uses a stub character-trigram embedder on a regenerated prompt bank. Audit #6 adds `tests/test_audit_fixes.py`, which checks exact disjointness and the recorded similarity audit on the shipped files.
