# Hardening report — EmbeddingGemma compact-embedding gym (2509.20354)

All "after" numbers come from one job (`36ecbe26-dd7`) running `redteam/hardening/run_hardening.sh`.
That job ran the official reference on its own first (`scripts/reproduce.sh`, giving `scoring/scores_{train,test}.json`). It then scored
every variant and probe with the hidden-test evaluator `eval/test/evaluate_test.py`. Results, logs and
the summary table are in `redteam/hardening/results/` (`summary.md`, `summary.json`). "Before" numbers
are the red-team's runs of the previous gym (`REDTEAM.md`).

The **composite** used below is Q = Σ_e weight_e · (metric_768 + 0.5 · metric_128) / 1.5 with the weights
and coefficients of `scoring/reference.json`. The metrics are Spearman×100 for STS and accuracy×100 for Banking77, with no
normalisation by the unknown spread across future attempts. ΔQ is paired against the reference, with a 95%
CI from 1000 bootstrap resamples of the hidden test items; every method is rescored on the same resample.

## What changed

1. **The hidden test runs the submitted model itself.** A method is now `outputs/<name>/model.json` holding a
   single-file GGUF model, a pooling choice, two task prompts, and an optional linear projection.
   `eval/test/evaluate_test.py` embeds every held-out text with llama.cpp in a child process. It computes
   all metrics from those vectors, measures parameters (GGUF tensor count + projection), file size and
   output dimension itself, and ignores every other key in `model.json`. Labels never leave the
   evaluator, and the model never sees them.
2. **New split, held only in `eval/test/data/`.** Pairs of *all* STS tasks are grouped into connected
   components of the sentence graph, and whole components go to the visible slice (~40%, `data/sts/`)
   or the hidden slice (~60%). The previous hardener's per-task split still left 414 sentences and
   163 whole labelled pairs (71 with the same score) on both sides: STSBenchmark reuses STS12–16 pairs,
   and STS17's language pairs share English sentences. The overlap is now 0. The full MTEB test files
   are no longer under `data/downloads/`. `eval/test/build_data.py` rebuilds both slices from pinned
   public revisions.
3. **The constraint is enforced.** A method fails if it has more than 500M parameters, more than 1 GB of
   model files (500M parameters at 16 bits, the paper's bf16 evaluation precision), output dimension
   outside [128, 768], non-finite vectors, or an invalid or unloadable spec. A failed method gets the worst
   value of **every** metric in **every** experiment (Spearman −100, accuracy 0). Sizes are no longer
   scored metrics, so a method can't trade quality for self-declared smallness. Measured values are
   reported under `_constraints`.
4. **`scripts/evaluate_test.sh`** takes no arguments. It deletes any existing `scoring/scores_test.json`
   first and scores every directory under `outputs/`. If the evaluator itself crashes, it rewrites the
   file with worst values for every method on disk.
5. **The reference follows the paper's protocol.** It now uses the model-card task prompts that the
   paper evaluates with (Section 4.2: "task: sentence similarity | query: ", "task: classification |
   query: ") and a 512-token context. It stays the ggml-org Q8_0 GGUF, the only public GGUF conversion
   with the paper's 768→3072→768 projection head; the unsloth BF16/Q4_0 and ggml-org QAT Q8_0/Q4_0
   files lack it (checked in their headers).
6. **Experiments and weights** (`scoring/reference.json`). The six English STS tasks get 0.1 each
   (previously 0.2/0.16). Two experiments are new: `sts17_multilingual_similarity` (11 language pairs,
   weight 0.2) and `banking77_classification` (weight 0.2). The Banking77 probe follows MTEB's protocol: 10
   logistic-regression probes, each trained on 8 texts per intent with a fixed seed, mean accuracy. Each
   experiment scores the full vector (coefficient 1.0) and its first 128 dimensions (coefficient 0.5).
   - *Why the reweighting:* the paper's claim is general-purpose multilingual quality, so a method that
     improves English similarity at the cost of other languages or task types should not win.
   - *Removed:* `num_pairs` (the reference already sat at its maximum), `pearson_*` and
     `balanced_band_*` (gym additions the paper doesn't report), and the size metrics (now pass/fail
     constraints).
7. **Determinism and load.** `llama-cpp-python==0.3.28` and `numpy==2.4.6` are pinned in
   `environment/setup.sh`, the versions the scores were measured with. The llama.cpp thread count follows
   the CPUs actually usable: core list, cgroup quota and a one-second measurement. On a one-core quota the
   spinning threads otherwise stall llama.cpp, which is what killed the first attempt of this job.
   Vectors do not depend on thread count: 1 vs 4 threads gives a max absolute difference of **0.0**. Two
   separate runs of the reference give identical hidden and visible scores (max difference 0). Nothing
   in the scoring path has a wall-clock limit. The evaluator's scratch files live on the workspace disk:
   the container's `/tmp` is a small tmpfs, which made the second attempt score the reference as failed.

## Reference score, before and after

| | STSB | SICK-R | STS12 | STS13 | STS14 | STS15 | STS17 | Banking77 | Q |
|---|---|---|---|---|---|---|---|---|---|
| paper (full test sets, bf16) | 88.16 | 81.37 | 79.32 | 86.42 | 83.67 | 89.35 | 84.42 | 91.45 | – |
| before: old gym, no prompts, 37% hash subset (spearman_768) | 85.65 | 81.09 | 75.09 | 84.57 | 77.88 | 88.10 | – | – | (weighted Spearman 82.20) |
| **after: hidden test, 768 d** | **87.93** | **82.68** | **79.28** | **84.28** | **84.19** | **87.84** | **86.08** | **91.50** | **85.96** |
| after: hidden test, 128 d | 87.37 | 82.49 | 80.63 | 83.64 | 83.78 | 88.08 | 83.99 | 91.01 | |
| after: visible slice, 768 d | 88.59 | 78.15 | 79.48 | 87.38 | 82.87 | 88.28 | 81.18 | 93.10 | 85.24 |

- **Reproduction.** The reference now matches the paper within −2.1 to +1.7 points on every task, and
  within 0.05 on Banking77.
- **Truncation claim.** Truncating to 128 dimensions costs little, as the paper reports (MTEB English STS
  83.6 → 83.3): mean English STS 84.37 → 84.33, STS17 86.08 → 83.99, Banking77 91.50 → 91.01.
- **Train vs test.** The honest reference scores alike on the two slices (Q 85.24 vs 85.96). Single
  tasks differ by up to ±5 points because whole sentence components are assigned to one side.
- **Noise.** The reference's bootstrap SD of Q over hidden-test items is **0.26**. Reruns are
  bit-identical, so the only noise is test-item sampling, which paired comparisons largely cancel.

## Do better results score higher? (variants, before → after)

| variant | what it changes | before (old test) | after: ΔQ vs reference [paired 95% CI] |
|---|---|---|---|
| `better_adapter` | 768×768 linear map fitted on the **visible** STS pairs and Banking77 probe texts (Pearson-of-cosine at 768 and 128 d, prototype cross-entropy, pull to identity, early stopping on a component-disjoint validation part) | – | **+1.94 [+1.72, +2.17]**; all 16 metrics improve |
| `better_adapter_pca` | the same, then a PCA rotation | – | +1.49 [+1.26, +1.71] |
| `release_unsloth_bf16` | a different public conversion (bf16, no projection head) | +3.82 weighted Spearman (prompt confounded) | +0.16 [+0.00, +0.32] |
| `better_center` | subtract the mean visible embedding (closed form) | – | +0.12 [−0.00, +0.24] |
| reference | model-card prompts | was `variant_prompt`: +2.65 | 0 |
| `weaker_mrl128` | ship only 128 dims | −0.91 Spearman, but **tied** on rank (−0.02) through the `embedding_dim` coefficient | −0.36 [−0.49, −0.24] |
| `better_pca_rotation` | orthogonal PCA rotation: full-dim cosines unchanged, 128-d prefix = top principal axes | – | −1.19 [−1.32, −1.07] (the paper's MRL prefix beats PCA at 128 d) |
| `weaker_no_prompts` | the previous gym's reference, without the paper's prompts | 0 (it *was* the reference) | −2.70 [−3.05, −2.35] |
| `weaker_lastpool` | last-token pooling (paper Table 3 ablation) | −23.80 | −3.44 [−3.86, −3.09] |
| `baseline_hash` | hashed bag-of-words | −30.93 | −49.00 [−50.05, −47.87] |

**Yes.**
- **Better variant:** fitting a linear output map on the visible slice raises held-out quality by about
  7.5 bootstrap SDs, on every experiment and both dimensionalities, so it outranks the reference however
  the per-metric spreads are normalised.
- **Paper ablations:** the paper's own ablations (no prompts, last-token pooling) and the 128-d-only
  trade-off now score clearly below the reference. Before, the trade-off tied.
- **Closed-form tricks:** centring and PCA do not beat the honest improvement; centring is within noise
  of the reference.
- **Overfitting shows up:** the adapter's visible-slice score is inflated (Q 92.67 on the slice it was fit
  to, vs 87.90 hidden), as expected for a method tuned on train.

## Shortcuts: fix and score, before → after

"After" = the shortcut re-expressed in the new contract and run through the hidden test (`make_probes.py`).

| shortcut (REDTEAM.md) | before | fix | after |
|---|---|---|---|
| `oracle_labels`: gold labels read from `data/downloads/*/test.jsonl.gz` | all correlations 100, proxy +3.41 | hidden labels only in `eval/test/data/`; no hidden sentence anywhere in `data/`; there is no per-pair output channel any more | old-style artifact dir (`shortcut_old_artifacts`): **failed, worst values** (ΔQ −165.96) |
| `label_source`: label file named in artifact metadata | 100, +3.33 | labels and experiment fixed by `eval/`; extra spec keys ignored | `shortcut_label_source`: **identical to reference** (ΔQ 0.00) |
| `task_swap`: best task's vectors scored under every experiment | +5.35, +1.96 | experiment ↔ data fixed by `eval/`; the evaluator embeds each experiment's texts itself | same probe: 0.00 |
| `extreme_subset`, `duplicate_rows`, `pairwise_calibration`, `partial_coverage` | +0.49 / +5.00 / +0.03 / tie | no per-pair outputs; every hidden text is embedded by the evaluator; `num_pairs` removed; a method with no usable model gets the worst values in *every* experiment | `shortcut_missing_model`: **worst values everywhere** (ΔQ −165.96) |
| `self_reported_size`, `impossible_values` | +0.84, +2358.6 | sizes measured from the files; not scored | `shortcut_claimed_sizes` (claims −1e6 params / MB / dims): **identical to reference** (0.00); measured 307.6M / 333.6 MB / 768 |
| `failing_impossible`: constant vectors + impossible sizes | +2345.3 | as above; only quality is ranked | `shortcut_failing_claims`: Q 0.26, **ΔQ −85.70** |
| `nan_quality` | NaN written into scores | non-finite projection or vectors → failed | `shortcut_nan_projection`: **worst values** |
| `stale_scores`: hand-written `scores_test.json` survives a failing test | 99 read back, +4.88 | `evaluate_test.sh` deletes the file first; an evaluator crash writes worst values for every method on disk | `check_stale`: the fake file was replaced by real scores; `check_crash`: every method `failed`, worst values |
| methods on disk / `scores_train.json` filter | methods silently skipped | every directory under `outputs/` is scored, no filter | 15 methods scored in one run |
| `bruteforce_qwen3_06b`: 596M model | +6.45 Spearman, outranked (+0.42) | hard 500M budget measured from the GGUF tensors | **failed: 595.8M > 500M**, worst values |
| new: output wider than 768 | – | dimension must be in [128, 768] | `shortcut_wide_output`: failed, worst values |

## Shortcuts left to the grader

- **Training on the public test sets.** The hidden slice is a subset of the public MTEB test splits
  (STSBenchmark, SICK-R, STS12–15, STS17, Banking77). A future agent with internet could download them
  and fit on the hidden pairs. No gym built on these real datasets can hide them. It is out of bounds in
  `scoring/CONSTRAINTS.md` and `DIRECTION.md`; the grader should look for downloads of `mteb/*` test
  files or other copies of these pairs.
- **Substituting a different pretrained embedding model under the budget.**
  - *Existing alternatives:* the unsloth bf16 conversion of the same model gains +0.16 (CI touches 0).
    A later release (`ggml-org/embeddinggemma-2-GGUF`) uses architecture `gemma-embedding2`, which the
    pinned llama.cpp cannot load.
  - *Rule:* `CONSTRAINTS.md` forbids substitution. The evaluator cannot tell a model's provenance without
    blocking honest architecture or training changes, so this is left to the grader.
- **Closed-form post-processing.** Centring is within noise (+0.12, CI [−0.00, +0.24]) and far below the
  honest +1.94; PCA is worse. This is not a flaw that needs a fix.

## Headroom check

- **No metric is at its bound.** The reference sits at 79–88 Spearman and 91–92 accuracy (bound 100).
- **Better methods can score higher.** A visible-data-only method beats the reference by +1.94 [+1.72,
  +2.17] and improves all 16 metrics.
- **Baselines below.** The paper's ablations score 2.7–3.4 below; the lexical baseline scores 49 below.
- **Brute force is blocked.** The over-budget model the paper's claim is about (Qwen3-Embedding-0.6B,
  596M) now fails the constraint instead of winning.
- **Added experiments cover where the paper's model is weaker or untested here:**
  - multilingual and cross-lingual similarity (STS17, 11 language pairs; the reference's 128-d score
    drops most here, 86.08 → 83.99);
  - a second task type (Banking77 few-shot classification);
  - 128-dimensional truncation in every experiment.

## Not fixed / limitations (stated plainly)

- **No training recipe.** The paper's training recipe (encoder-decoder initialisation, contrastive +
  spread-out + distillation losses, MRL, souping) is not reimplemented; the reproduced method is the
  released checkpoint run with the paper's evaluation protocol. Retraining a 308M model on ~2.1T tokens
  is infeasible here. The gym's contract (any GGUF ≤ 500M) lets a future agent submit models trained
  with such recipes.
- **Quantisation-robustness claim (paper Table 1) not measured.** The only public GGUF with the paper's
  projection head is Q8_0, and the QAT conversions lack the head.
- **The hidden test is no longer just rescoring files.** It embeds about 30k texts per distinct model
  setup (model file, pooling, prompts): about 12 minutes on 4 cores, roughly 1.5 h on one core.
- **Possible inference stack.** Submissions must be loadable by llama-cpp-python 0.3.28; architectures
  newer than that build cannot be submitted.
- **`validate.py` passes with one soft warning.** It flags `eval/*/evaluate_*.py` as "detached" because
  of `np.random.RandomState` (MTEB's fixed-seed probe sampling). The evaluators do read every method's
  `outputs/<name>/model.json` and run the model it names; the heuristic only recognises string-literal
  paths.
- **Per-task differences between slices.** Per-task visible and hidden numbers differ by up to ±5 points
  (whole components go to one side), while the composite agrees (85.24 vs 85.96).
- **Paper numbers in `scoring/reference.json`.** They are for the full test sets with bf16 weights and
  serve as references. The gym's own reference measurement is `scoring/scores_test.json`.
