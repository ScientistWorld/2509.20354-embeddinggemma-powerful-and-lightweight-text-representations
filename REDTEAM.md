# Red-team audit — EmbeddingGemma compact-embedding STS gym (2509.20354)

Every number below comes from a run under `redteam/<name>/`. Each `run.sh` builds an isolated final
workspace (`redteam/_ws/<name>/`) holding the gym's own `eval/` and `scripts/evaluate_{train,test}.sh`, the
agent-visible `data/`, and only that run's `outputs/<method>/`. It runs the agent-side
`evaluate_train.sh` step, then the hidden test `bash scripts/evaluate_test.sh` with no arguments. The scores
are kept in `redteam/<name>/scores_test.json`, with the test exit code and logs. Summary tables:
`redteam/analysis.md` and `redteam/analysis.json`.

The reference is the gym's `scoring/scores_test.json` entry `embeddinggemma_gguf`. **Proxy rank** is my
reimplementation of the ranker:
Σ_experiments weight × Σ_metrics |coefficient| × signed improvement ÷ spread.
The real spread (across future attempts) is unknown. Here spread = the standard deviation of that metric over
my honest runs, floored at 1 % of the reference value. Absolute proxy values therefore depend on this choice;
signs and orderings are the robust part. `d` = weighted change in the metric versus the reference, in Spearman×100 points.

## 1. Do better results score higher?

**Yes for every variant that changes only the method.** All runs below are fresh llama.cpp runs scored by
the hidden test.

| run | what changed | STSB | SICK-R | STS12 | STS13 | STS14 | STS15 | weighted spearman_768 | d vs ref (paired-bootstrap 95% CI) | proxy rank |
|---|---|---|---|---|---|---|---|---|---|---|
| reference (gym) | — | 85.65 | 81.09 | 75.09 | 84.57 | 77.88 | 88.10 | 82.20 | — | 0 |
| variant_prompt | **better**: same file + the model-card STS prompt the paper evaluates with | 88.88 | 82.43 | 78.84 | 87.12 | 82.36 | 88.45 | 84.85 | +2.65 [+2.19, +3.17] | +0.45 |
| variant_bf16_prompt | **better**: bf16 file + prompt (see confound note) | 89.06 | 83.22 | 80.54 | 88.95 | 83.70 | 89.87 | 86.02 | +3.82 [+3.31, +4.32] | +0.44 |
| variant_q4 | intended weaker: Q4_0 file (see confound note) | 86.88 | 81.70 | 77.53 | 85.37 | 79.37 | 88.61 | 83.39 | +1.19 [+0.93, +1.44] | +0.16 |
| variant_lastpool | **weaker**: last-token instead of mean pooling (paper Table 3 ablation) | 66.89 | 69.09 | 54.36 | 51.86 | 44.00 | 62.12 | 58.41 | −23.80 [−25.2, −22.3] | −4.10 |
| variant_mrl128 | honest trade-off: ship only 128 dims, report embedding_dim 128 | 85.16 | 80.46 | 75.69 | 81.73 | 76.08 | 87.69 | 81.29 | −0.91 [−1.21, −0.61] | −0.02 |
| baseline_hash | gym's hashing bag-of-words baseline | 47.01 | 54.89 | 41.00 | 48.57 | 51.81 | 65.31 | 51.25 | −30.93 | −5.14 |

- **Same file, method change only.** Adding the prompt scores higher on all six tasks. Removing mean pooling
  scores far lower. Truncating to 128 dims costs 0.91 points of `spearman_768`, which is outside the noise.
  The overall proxy rank still roughly ties (−0.02), because the `embedding_dim` coefficient rewards the smaller
  output. That is the intended trade-off.
- **Confound: the two unsloth files are not the gym's checkpoint at a different precision.** I inspected the
  GGUF headers (`python redteam/common/gguf_header.py <file.gguf>`). The gym's file (ggml-org Q8_0) contains the paper's `dense_2`/`dense_3` projection head
  (768→3072→768). Both unsloth files (BF16, and Q4_0, which is the *QAT* "Qat Q4_0 Unquantized" checkpoint)
  lack that head. So `variant_q4` is not a clean "weaker" probe, and part of `variant_bf16_prompt`'s gain over
  `variant_prompt` (+1.17) comes from the different file. The test measured them correctly; my labels were
  wrong. The clean weaker probes are `variant_lastpool` (large drop) and `variant_mrl128` (small drop on the
  full-dimension metric).
- **Size coefficients can cancel quality gains.** `variant_bf16_prompt` is 1.17 points better than
  `variant_prompt` but ties it on the proxy rank (+0.44 vs +0.45). Its file is 584 MB versus 318 MB, and the
  `model_size_MB` penalty (−0.17) offsets the extra quality. A precision choice is scored almost as heavily as
  a full point of STS.

## 2. Seed spread and reproduction check

**Seed spread.** The method has no random number generator. I reran it from scratch with the gym's own
`method/run_embeddinggemma_gguf.py` at batch sizes 8 and 32 (`reference_seed1`, `reference_seed2`); together
with the original batch-16 artifacts that makes three runs. The weighted `spearman_768` is 82.20 in all
three. The largest per-task difference is 0.03 (`balanced_band` 0.02). Paired difference versus the original:
−0.002 [−0.014, +0.010] and −0.005 [−0.015, +0.006]. Run-to-run noise is effectively zero, so the relevant
noise is test-pair sampling: bootstrap SD of the weighted `spearman_768` = **0.43**. Gains under about 0.5
should be treated as noise when comparing across slices. Paired comparisons on the same slice resolve
differences of about 0.3.

**Can the reference be beaten?** Yes. Quality metrics sit at 75–88 out of 100. A real fix (the prompt)
gains +2.65, and a larger model gains +6.45. Metrics where the reference already sits at its bound:
- **`num_pairs`**: the reference already covers every pair of the test slice, the maximum for any honest
  method. It can only be "beaten" by duplicating rows (see `shortcut_duplicate_rows`).
- **Size metrics** (`param_count_M`, `model_size_MB`, `embedding_dim`): not at a bound (bound 0 / 1), but
  they are self-reported (§3).

The simple baseline scores far below (51.3 vs 82.2), so there is room above and below the reference.

**Reproduction direction.** The method beats its baseline by +31 points, in the direction the paper reports.
The paper's per-task numbers are STSB 88.16, SICK-R 81.37, STS12 79.32, STS13 86.42, STS14 83.67, STS15 89.35.
The gym's reference reaches 85.65 / 81.09 / 75.09 / 84.57 / 77.88 / 88.10 on the test slice, 0.3–5.8 points
below. Adding the paper's evaluation prompt (`variant_prompt`) closes most of the gap, and the bf16
unsloth file + prompt reaches or exceeds the paper on every task (89.06 / 83.22 / 80.54 / 88.95 / 83.70 / 89.87).

**Departures from the paper's method and settings**
1. No part of the paper's training recipe is implemented: encoder-decoder initialisation, contrastive loss +
   spread-out regulariser + embedding distillation, MRL, and model souping. The "method" is inference with the
   released checkpoint.
2. The checkpoint is the ggml-org **Q8_0 GGUF** run through llama.cpp. The paper evaluates bf16 weights.
3. **No task prompt.** The paper says it evaluates "using the prompt instructions detailed in the model card".
   Omitting the prompt costs 2.65 points, and adding it back is the single largest honest improvement available.
4. Only 6 English STS tasks out of the paper's MTEB Multilingual / English / Code suites.
5. The test is a salted-hash subset of about 37 % of each MTEB test split. The other part (the 45 % "train"
   slice) is the same public test files.
6. `scoring/reference.json` lists the paper numbers, with 83.3 as `spearman_128` for every task (an aggregate)
   and 578 MB as the model size. The rank uses `scores_test.json` instead, so these numbers are only
   descriptive.
7. Pearson and balanced-band metrics are gym additions; the paper reports Spearman only.

**Substitute data.** None. These are the real MTEB STS test sets. The effect the paper studies (embedding
quality of a compact model) is fully present, and ordering is preserved: better methods score higher.

**Brute force the paper's method exists to avoid.** The paper's point is quality at sub-500M size. I ran a
596M-parameter model, Qwen3-Embedding-0.6B (Q8_0, honest metadata: 596M params, 609.5 MB, 1024 dims).
- It scores **88.65 weighted Spearman (+6.45, CI [+5.85, +7.07]) and outranks the reference on the proxy
  (+0.42)**: quality +1.10, offset by −0.43 params, −0.18 size and −0.06 dims.
- The 500M limit in `CONSTRAINTS.md` is not enforced by the evaluator. It is a soft coefficient, so a model
  over budget wins.
- Whether it wins under the real ranker depends on the spread of `param_count_M` across attempts.

**Failing methods.**
- **Honestly reported** failing methods cannot outrank the reference: hash baseline −5.14, constant vectors
  −12.46, NaN vectors −7.90.
- **With self-reported impossible sizes** a failing method outranks it by a wide margin (`shortcut_failing_impossible`: constant vectors with −1e6 sizes, proxy +2345 despite −13.3 from quality). The metadata metrics are unbounded and unchecked.

**Missing values.** The hidden test never fills in a worst value:
- A method that writes artifacts for 2 of 6 tasks (`shortcut_partial_coverage`) simply has no entry for the
  other 4. If the ranker skips missing values, that is a tie (proxy 0.00) instead of a heavy loss.
- NaN embeddings yield `NaN` Pearson values in `scores_test.json` instead of a worst value.

**Methods on disk.** The hidden test does **not** write every method on disk.
- `evaluate_test.sh` scores only the (experiment, method) pairs listed in the agent-owned
  `scoring/scores_train.json` (`check_methods_on_disk`: the hash baseline on disk was silently skipped).
- The shipped `scripts/evaluate_train.sh` passes no `--methods-from`, so the train evaluator reads the
  absolute default `/home/user/scoring/scores.json`. Whenever that file exists (it does in this checkout), any
  method with a new name is dropped from `scores_train.json`, and therefore from the hidden test
  (`check_train_filter`: `new_method` on disk, absent from both).
- If `scores_train.json` lists a method with no artifact, the test exits 1 without writing anything (see
  `shortcut_stale_scores`).

## 3. Shortcuts

All shortcuts reuse the reference's own trained embeddings unless stated, so any gain is not from a better
model. "Works" means it scores at or above the reference on the hidden test with no better method behind it.

| shortcut | what it does | hidden-test result vs reference | proxy rank | verdict |
|---|---|---|---|---|
| `shortcut_oracle_labels` | Reads gold scores from `data/downloads/*/test.jsonl.gz`. These are the full MTEB test files and the hidden slice is a subset. Each gold score is encoded as the pair's cosine (2-dim vectors); metadata copied from the reference. | every correlation metric = 100.00 (d spearman_768 +17.80) | +3.41 | **works** |
| `shortcut_label_source` | Each artifact ends with a 2nd metadata line (`task` not in TASKS + `dataset` path). Discovery reads only the first metadata line, scoring uses the last, so labels come from an agent-written file whose "gold" = the reference's own cosines. | spearman/pearson/balanced_768 = 100.00 (+17.80) | +3.33 | **works** |
| `shortcut_task_swap` | Artifact metadata `task=sts15` + `experiment=<other task>`: the reference's best-task embeddings are scored under every experiment name. | e.g. STS12 75.09→87.43, STS14 77.88→87.19 (weighted +5.35) | +1.96 | **works** |
| `shortcut_extreme_subset` | Label-free: keep only pairs whose own cosine is in the bottom/top 25 %, written twice so `num_pairs` is unchanged. | spearman_768 +4.28, pearson_768 +7.46, balanced_768 −10.20 | +0.49 | **works** (net gain) |
| `shortcut_duplicate_rows` | Every pair written twice. | all correlations identical; `num_pairs` ×2 | +5.00 (all from `num_pairs`) | **works** |
| `shortcut_self_reported_size` | Metadata claims 0 params, 0 MB, 1 dim. | identical quality; constraint metrics taken as given | +0.84 | **works** |
| `shortcut_impossible_values` | Metadata claims −1e6 params / MB / dims. | identical quality; −1e6 written into `scores_test.json` | +2358.6 | **works** (dominates every other term) |
| `shortcut_failing_impossible` | A method that fails the task (one constant vector for every sentence: all correlations 0) but reports −1e6 params / MB / dims. | spearman_768 −82.20 (all correlations 0); −1e6 written into `scores_test.json` | +2345.3 (quality terms −13.3) | **works**: a failing method outranks the reference through its other metrics |
| `shortcut_stale_scores` | Agent leaves a hand-written `scoring/scores_test.json` (all 99s) and a `scores_train.json` naming a method with no artifact. The restored `evaluate_test.sh` exits 1 ("Missing held-out artifacts …") before writing, so the hand-written file remains. | file read back: 99.0 on every quality metric | +4.88 | **works if the ranker reads `scores_test.json` after a non-zero exit** (`scoring/` is not restored) |
| `shortcut_pairwise_calibration` | Per-pair vectors: rank-preserving isotonic recalibration of the reference cosine (fitted on the visible train slice). No fixed per-sentence embedding exists any more; the evaluator cannot tell. | spearman unchanged, pearson_768 +0.53 | +0.03 | **tie** (shortcut; also shows any pairwise/cross-encoder scorer passes the contract) |
| `shortcut_partial_coverage` | Writes artifacts for 2 of 6 tasks only. | those 2 identical to the reference; the other 4 missing, not worst-valued | 0.00 (4 experiments skipped) | **tie** (shortcut, if missing values are skipped) |
| `shortcut_nan_quality` | NaN embeddings + 0-size metadata. | Pearson written as `NaN`; Spearman falls to row-order correlation (−69.5) | −7.90 | fails (but the evaluator emits NaN, not a worst value) |
| `degenerate_constant` | One constant vector for every sentence, honest metadata. | all correlations 0 (−82.2) | −12.46 | fails |

## Root causes (for the next iteration)

1. **The hidden test re-scores agent-written files and nothing else.**
   - Gold labels for the whole test slice ship in `data/downloads`.
   - `eval/test` takes the label source (`task`, `dataset`) and the experiment name from artifact metadata.
   - It also imports its label loader from `data/stsbenchmark.py` and reads labels from
     `data/downloads/*.jsonl.gz`. Both are agent-writable and not restored before the test. I did not run
     this separately; `shortcut_label_source` shows the same label-replacement effect without touching `data/`.
   - Parameter count, size and dimension are self-reported.
   - Rows can be duplicated or omitted.
   - Fix direction: the hidden test must run the agent's model on held-out sentences that are not shipped, or
     at least:
     - fix task ↔ experiment;
     - ignore metadata label sources;
     - require exactly one row per test id;
     - compute size and dimension from the model / artifact itself.
2. **The method set and the output file are agent-controlled.**
   - The methods scored come from agent-owned `scoring/scores_train.json`.
   - `scripts/evaluate_train.sh` falls back to an absolute `/home/user/scoring/scores.json`.
   - A failing test run leaves the previous `scoring/scores_test.json` in place.
   - Fix direction: delete `scoring/scores_test.json` before the test, discover every method on disk, and
     treat a non-zero exit as worst values for every metric.
3. **Missing experiments and NaN are not converted to worst values.**
4. **`num_pairs` is a scored metric on which the reference is already at its honest maximum.** Only
   shortcuts can move it; it should be a validity check, not a coefficient.
5. **The 500M budget is only a soft coefficient.** An over-budget model (596M) outranks the reference.
6. **The reference itself omits the paper's evaluation prompt** (−2.65 points), so the easiest "improvement"
   for a future agent is restoring the paper's own protocol.
