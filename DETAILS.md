# Overview

- **Paper ID:** 2509.20354
- **Title:** EmbeddingGemma: Powerful and Lightweight Text Representations
- **Domain:** Natural Language Processing / Text Embeddings
- **TL;DR:** The paper introduces a compact 308M-parameter embedding model that achieves strong MTEB performance for its size and remains robust under truncation and quantization.

## Short Summary

EmbeddingGemma targets the quality-efficiency tradeoff in text embeddings. It adapts Gemma 3 into an encoder-style embedding model, trains with contrastive learning, spread-out regularization, teacher embedding matching, Matryoshka losses, and model souping. The released model is evaluated across multilingual, English, code, and cross-lingual retrieval benchmarks.

## Key Results

- STSBenchmark result reported in the paper: 88.16.
- MTEB multilingual mean task/type: 61.15 / 54.31 for the bf16 checkpoint.
- The paper reports strong aggregate quality even at 128 output dimensions.

---

# Problem Definition

## Research Question

Can a compact text embedding system produce high-quality general-purpose sentence representations while remaining small enough for local or on-device use?

## Why It Matters

Dense text embeddings power semantic search, retrieval, clustering, classification, and similarity scoring. Smaller models reduce memory, latency, and deployment cost, but they often lose accuracy on broad multilingual and multi-domain benchmarks.

## Success Criteria

A successful solution should score well on standard embedding benchmarks, preserve useful quality when embeddings are truncated to lower dimensions, and stay within a small model-size and parameter budget.

---

# Paper's Method

## Key Contribution

EmbeddingGemma is a 308M-parameter text embedding model designed to provide strong general-purpose embeddings under a small memory and parameter budget.

## Approach

The model is an encoder-only Transformer adapted from Gemma 3. The paper first adapts a decoder-only Gemma 3 checkpoint into an encoder-decoder model with a UL2/T5Gemma-style objective, then initializes the embedding model from the encoder. Inputs are encoded with bidirectional attention, mean pooled, and passed through projection layers to produce 768-dimensional embeddings.

Training combines hardness-weighted contrastive learning with in-batch negatives, a spread-out regularizer that encourages embeddings to use the space well, and geometric embedding distillation from a stronger teacher. Matryoshka Representation Learning applies losses to overlapping output prefixes so 512, 256, and 128-dimensional embeddings remain useful. The final released model is produced by unweighted model souping over finetuned checkpoints trained on different optimized data mixtures.

## Main Claims

The primary claim is that a sub-500M parameter embedding model can reach state-of-the-art quality for its size across MTEB multilingual, English, and code benchmarks.

Secondary claims are that the model remains useful under lower-dimensional embedding truncation and quantized weights, and that encoder-decoder initialization, mean pooling, and model souping each contribute to the reported quality.

---

# Evaluation

## Metrics

The reproduction evaluates semantic textual similarity/relatedness on MTEB STSBenchmark, SICK-R, STS12, STS13, STS14, and STS15 test splits. For each sentence pair, a system writes two embedding vectors. Evaluation computes cosine similarity between the vectors and reports Spearman correlation with the human similarity score, multiplied by 100.

The evaluator also reports embedding dimensionality, parameter count, model artifact size, and evaluated pair count. Higher Spearman is better. Lower parameter count, lower model size, and lower embedding dimensionality are constraints, not primary benefit metrics.

## Baselines and Targets

The paper reports 88.16 on STSBenchmark, 81.37 on SICK-R, 79.32 on STS12, 86.42 on STS13, 83.67 on STS14, and 89.35 on STS15 for the proposed compact embedding model in its full MTEB English results. The paper also reports that 128-dimensional embeddings remain strong in aggregate MTEB English evaluation; this environment therefore evaluates both full embeddings and the first 128 dimensions.

The included baseline is a non-neural hashing bag-of-words embedder. It is not a paper baseline; it is included to verify that the STS task is non-trivial and that the evaluator reads method artifacts rather than generating scores internally.

## Evaluation Protocol

Run `scripts/reproduce.sh` to produce method and baseline artifacts, then call `scripts/evaluate.sh`. The evaluator reads JSONL embedding artifacts from `outputs/*/*_embeddings.jsonl` and writes `scoring/scores.json`.

By default, `scripts/evaluate.sh` scores all available artifacts for the configured STS-family tasks: STSBenchmark, SICK-R, STS12, STS13, STS14, and STS15. It can also score explicitly passed JSONL artifacts, such as the diagnostic hashing baseline.

Future systems should write the same artifact format: a metadata JSON line followed by one JSON object per sentence pair with `id`, `embedding1`, and `embedding2`. The evaluator owns the gold labels for the configured tasks; legacy artifacts that include `score` are still accepted.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 04:00] - none
- Read the paper and identified EmbeddingGemma's architecture, training recipe, benchmark metrics, and compactness constraints.
- Implemented method, baseline, and evaluation scaffolding; no job has completed yet, so no milestone above `none` is claimed.

### [2026-06-13 04:10] - none
- Job `85a32e0d-c1e` failed before experiments due to a missing workspace import path in container execution.
- Patched shell entrypoints to export the repository root on `PYTHONPATH`; no method run completed yet.

### [2026-06-13 04:15] - method_runs
- Job `0873485c-97d` ran the actual released EmbeddingGemma GGUF model end-to-end on 128 STSBenchmark pairs.
- Evaluation wrote `scoring/scores.json`; EmbeddingGemma scored 86.57 Spearman at 768 dimensions, clearly above the hash baseline's 19.28 on the same subset.

### [2026-06-13 04:25] - core_claim
- Job `69c2a1fe-0a7` ran the complete STSBenchmark test split with 1,379 pairs.
- Reproduced the paper's compact high-quality embedding claim on a reported task: EmbeddingGemma GGUF scored 84.86 Spearman at 768 dimensions versus the paper's 88.16, while keeping the 308M-parameter model constraint.
- The 128-dimensional truncation score was 84.15, matching the paper's claim that useful quality persists under low-dimensional embeddings.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 04:18] - core_claim
- Audited the prior workspace after milestone reset to `method_runs`.
- Confirmed the implementation uses the released EmbeddingGemma model artifact for real embedding computation, the evaluator reads saved artifacts independently, and `python validate.py --compare` passes for STSBenchmark.
- Added SICK-R as a second paper-reported MTEB English STS-style task; job pending to compute the new artifact before claiming `core_claim_plus`.

### [2026-06-13 04:27] - core_claim_plus
- Job `c03c3375-521` completed SICK-R on 9,927 sentence pairs.
- EmbeddingGemma GGUF reached 80.17 Spearman at 768 dimensions versus the paper's 81.37, and 79.53 Spearman using the first 128 dimensions.
- Added STS12, STS13, STS14, and STS15 as additional paper-reported English STS tasks; job pending before claiming any higher milestone.

### [2026-06-13 04:43] - secondary_claims
- Job `28b96661-9c7` completed STS12, STS13, STS14, and STS15 using the released EmbeddingGemma GGUF Q8 artifact.
- The reusable scorer now covers six paper-reported English STS-style MTEB tasks: STSBenchmark, SICK-R, STS12, STS13, STS14, and STS15.
- Reproduced the secondary compact-embedding behavior across these tasks by scoring both full 768-dimensional embeddings and first-128-dimensional truncated embeddings under fixed 308M parameter and 318 MB Q8 artifact constraints.
- `python validate.py --compare` passes for all reproduced experiments.

### [2026-06-13 04:15] - method_runs
- Ran the released EmbeddingGemma 300M GGUF Q8 model end-to-end on STSBenchmark artifacts.
- Wrote reusable embedding JSONL outputs and evaluated them without importing from `method/`.

### [2026-06-13 04:25] - core_claim
- Completed the full STSBenchmark test split with 1,379 sentence pairs.
- Reproduced the core compact-embedding claim on one MTEB task: EmbeddingGemma Q8 reached 84.86 Spearman at 768 dimensions and 84.15 with the first 128 dimensions, while the hash baseline was far lower.
- Included compactness constraints in scoring: 308M parameters, 318 MB Q8 GGUF artifact, 768-dimensional full embeddings, and 128-dimensional truncated scoring.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 04:52] - core_claim_plus
- Confirmed the existing six-task STS-family reproduction validates with `python validate.py --compare`.
- Tightened the artifact contract so method and baseline outputs no longer need to carry gold similarity labels; evaluation now owns labels for configured tasks.
- Kept the milestone at `core_claim_plus` because this turn improves benchmark hygiene rather than adding a new paper result.

### [2026-06-13 04:54] - secondary_claims
- Audited `method/`, `eval/`, scripts, scoring, and documentation after continuation.
- Restored `secondary_claims`: the released EmbeddingGemma GGUF method reproduces the compact-model inference claim on six paper-reported STS-family tasks and the evaluator also measures the paper's 128-dimensional truncation robustness claim.
- Existing ignored output artifacts still contain legacy `score` fields, so a CPU regeneration job is being submitted to refresh them under the label-free artifact contract.

### [2026-06-13 05:19] - secondary_claims
- Reviewed job `d5798f75-874`: the container run completed all six label-free artifacts, but STSBenchmark was mis-scored because raw source IDs are duplicated in that dataset.
- Fixed dataset IDs to use stable composite row IDs and tightened evaluator compatibility handling for legacy source-ID artifacts.
- Local validation restores STSBenchmark to 84.86 Spearman at 768 dimensions and 84.15 at 128 dimensions, preserving the `secondary_claims` milestone.

### [2026-06-13 05:36] - secondary_claims
- Job `5e70be3e-542` completed the full six-task CPU rerun in the container after the duplicate-ID fix.
- Regenerated method artifacts are label-free and have unique composite IDs for every configured task.
- `python validate.py --compare` passed in the job, so the reproduction remains complete at `secondary_claims`.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 04:52] - core_claim_plus
- Confirmed the existing six-task STS-family reproduction validates with `python validate.py --compare`.
- Tightened the artifact contract so method and baseline outputs no longer need to carry gold similarity labels; evaluation now owns labels for configured tasks.
- Kept the milestone at `core_claim_plus` because this turn improves benchmark hygiene rather than adding a new paper result.

### [2026-06-13 04:54] - secondary_claims
- Audited `method/`, `eval/`, scripts, scoring, and documentation after continuation.
- Restored `secondary_claims`: the released EmbeddingGemma GGUF method reproduces the compact-model inference claim on six paper-reported STS-family tasks and the evaluator also measures the paper's 128-dimensional truncation robustness claim.
- Existing ignored output artifacts still contain legacy `score` fields, so a CPU regeneration job is being submitted to refresh them under the label-free artifact contract.

### [2026-06-13 05:19] - secondary_claims
- Reviewed job `d5798f75-874`: the container run completed all six label-free artifacts, but STSBenchmark was mis-scored because raw source IDs are duplicated in that dataset.
- Fixed dataset IDs to use stable composite row IDs and tightened evaluator compatibility handling for legacy source-ID artifacts.
- Local validation restores STSBenchmark to 84.86 Spearman at 768 dimensions and 84.15 at 128 dimensions, preserving the `secondary_claims` milestone.

### [2026-06-13 05:36] - secondary_claims
- Job `5e70be3e-542` completed the full six-task CPU rerun in the container after the duplicate-ID fix.
- Regenerated method artifacts are label-free and have unique composite IDs for every configured task.
- `python validate.py --compare` passed in the job, so the reproduction remains complete at `secondary_claims`.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 04:52] - core_claim_plus
- Confirmed the existing six-task STS-family reproduction validates with `python validate.py --compare`.
- Tightened the artifact contract so method and baseline outputs no longer need to carry gold similarity labels; evaluation now owns labels for configured tasks.
- Kept the milestone at `core_claim_plus` because this turn improves benchmark hygiene rather than adding a new paper result.

### [2026-06-13 04:54] - secondary_claims
- Audited `method/`, `eval/`, scripts, scoring, and documentation after continuation.
- Restored `secondary_claims`: the released EmbeddingGemma GGUF method reproduces the compact-model inference claim on six paper-reported STS-family tasks and the evaluator also measures the paper's 128-dimensional truncation robustness claim.
- Existing ignored output artifacts still contain legacy `score` fields, so a CPU regeneration job is being submitted to refresh them under the label-free artifact contract.

### [2026-06-13 05:19] - secondary_claims
- Reviewed job `d5798f75-874`: the container run completed all six label-free artifacts, but STSBenchmark was mis-scored because raw source IDs are duplicated in that dataset.
- Fixed dataset IDs to use stable composite row IDs and tightened evaluator compatibility handling for legacy source-ID artifacts.
- Local validation restores STSBenchmark to 84.86 Spearman at 768 dimensions and 84.15 at 128 dimensions, preserving the `secondary_claims` milestone.

### [2026-06-13 05:36] - secondary_claims
- Job `5e70be3e-542` completed the full six-task CPU rerun in the container after the duplicate-ID fix.
- Regenerated method artifacts are label-free and have unique composite IDs for every configured task.
- `python validate.py --compare` passed in the job, so the reproduction remains complete at `secondary_claims`.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 04:52] - core_claim_plus
- Confirmed the existing six-task STS-family reproduction validates with `python validate.py --compare`.
- Tightened the artifact contract so method and baseline outputs no longer need to carry gold similarity labels; evaluation now owns labels for configured tasks.
- Kept the milestone at `core_claim_plus` because this turn improves benchmark hygiene rather than adding a new paper result.

### [2026-06-13 04:54] - secondary_claims
- Audited `method/`, `eval/`, scripts, scoring, and documentation after continuation.
- Restored `secondary_claims`: the released EmbeddingGemma GGUF method reproduces the compact-model inference claim on six paper-reported STS-family tasks and the evaluator also measures the paper's 128-dimensional truncation robustness claim.
- Existing ignored output artifacts still contain legacy `score` fields, so a CPU regeneration job is being submitted to refresh them under the label-free artifact contract.

### [2026-06-13 05:19] - secondary_claims
- Reviewed job `d5798f75-874`: the container run completed all six label-free artifacts, but STSBenchmark was mis-scored because raw source IDs are duplicated in that dataset.
- Fixed dataset IDs to use stable composite row IDs and tightened evaluator compatibility handling for legacy source-ID artifacts.
- Local validation restores STSBenchmark to 84.86 Spearman at 768 dimensions and 84.15 at 128 dimensions, preserving the `secondary_claims` milestone.

### [2026-06-13 05:36] - secondary_claims
- Job `5e70be3e-542` completed the full six-task CPU rerun in the container after the duplicate-ID fix.
- Regenerated method artifacts are label-free and have unique composite IDs for every configured task.
- `python validate.py --compare` passed in the job, so the reproduction remains complete at `secondary_claims`.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 04:52] - core_claim_plus
- Confirmed the existing six-task STS-family reproduction validates with `python validate.py --compare`.
- Tightened the artifact contract so method and baseline outputs no longer need to carry gold similarity labels; evaluation now owns labels for configured tasks.
- Kept the milestone at `core_claim_plus` because this turn improves benchmark hygiene rather than adding a new paper result.

### [2026-06-13 04:54] - secondary_claims
- Audited `method/`, `eval/`, scripts, scoring, and documentation after continuation.
- Restored `secondary_claims`: the released EmbeddingGemma GGUF method reproduces the compact-model inference claim on six paper-reported STS-family tasks and the evaluator also measures the paper's 128-dimensional truncation robustness claim.
- Existing ignored output artifacts still contain legacy `score` fields, so a CPU regeneration job is being submitted to refresh them under the label-free artifact contract.

### [2026-06-13 05:19] - secondary_claims
- Reviewed job `d5798f75-874`: the container run completed all six label-free artifacts, but STSBenchmark was mis-scored because raw source IDs are duplicated in that dataset.
- Fixed dataset IDs to use stable composite row IDs and tightened evaluator compatibility handling for legacy source-ID artifacts.
- Local validation restores STSBenchmark to 84.86 Spearman at 768 dimensions and 84.15 at 128 dimensions, preserving the `secondary_claims` milestone.

### [2026-06-13 05:36] - secondary_claims
- Job `5e70be3e-542` completed the full six-task CPU rerun in the container after the duplicate-ID fix.
- Regenerated method artifacts are label-free and have unique composite IDs for every configured task.
- `python validate.py --compare` passed in the job, so the reproduction remains complete at `secondary_claims`.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 04:52] - core_claim_plus
- Confirmed the existing six-task STS-family reproduction validates with `python validate.py --compare`.
- Tightened the artifact contract so method and baseline outputs no longer need to carry gold similarity labels; evaluation now owns labels for configured tasks.
- Kept the milestone at `core_claim_plus` because this turn improves benchmark hygiene rather than adding a new paper result.

### [2026-06-13 04:54] - secondary_claims
- Audited `method/`, `eval/`, scripts, scoring, and documentation after continuation.
- Restored `secondary_claims`: the released EmbeddingGemma GGUF method reproduces the compact-model inference claim on six paper-reported STS-family tasks and the evaluator also measures the paper's 128-dimensional truncation robustness claim.
- Existing ignored output artifacts still contain legacy `score` fields, so a CPU regeneration job is being submitted to refresh them under the label-free artifact contract.

### [2026-06-13 05:19] - secondary_claims
- Reviewed job `d5798f75-874`: the container run completed all six label-free artifacts, but STSBenchmark was mis-scored because raw source IDs are duplicated in that dataset.
- Fixed dataset IDs to use stable composite row IDs and tightened evaluator compatibility handling for legacy source-ID artifacts.
- Local validation restores STSBenchmark to 84.86 Spearman at 768 dimensions and 84.15 at 128 dimensions, preserving the `secondary_claims` milestone.

### [2026-06-13 05:36] - secondary_claims
- Job `5e70be3e-542` completed the full six-task CPU rerun in the container after the duplicate-ID fix.
- Regenerated method artifacts are label-free and have unique composite IDs for every configured task.
- `python validate.py --compare` passed in the job, so the reproduction remains complete at `secondary_claims`.

### [2026-06-13 06:13] - secondary_claims
- Final verification removed an unrun Banking77 extension from scripts, scoring, and documentation so the gym only exposes completed experiments.
- Verified all download URLs return HTTP 200, no committed code references `shared/`, and `eval/` remains independent from `method/`.
- `python validate.py --compare`, shell syntax checks, and Python bytecode compilation all pass; milestone remains `secondary_claims`.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 04:52] - core_claim_plus
- Confirmed the existing six-task STS-family reproduction validates with `python validate.py --compare`.
- Tightened the artifact contract so method and baseline outputs no longer need to carry gold similarity labels; evaluation now owns labels for configured tasks.
- Kept the milestone at `core_claim_plus` because this turn improves benchmark hygiene rather than adding a new paper result.

### [2026-06-13 04:54] - secondary_claims
- Audited `method/`, `eval/`, scripts, scoring, and documentation after continuation.
- Restored `secondary_claims`: the released EmbeddingGemma GGUF method reproduces the compact-model inference claim on six paper-reported STS-family tasks and the evaluator also measures the paper's 128-dimensional truncation robustness claim.
- Existing ignored output artifacts still contain legacy `score` fields, so a CPU regeneration job is being submitted to refresh them under the label-free artifact contract.

### [2026-06-13 05:19] - secondary_claims
- Reviewed job `d5798f75-874`: the container run completed all six label-free artifacts, but STSBenchmark was mis-scored because raw source IDs are duplicated in that dataset.
- Fixed dataset IDs to use stable composite row IDs and tightened evaluator compatibility handling for legacy source-ID artifacts.
- Local validation restores STSBenchmark to 84.86 Spearman at 768 dimensions and 84.15 at 128 dimensions, preserving the `secondary_claims` milestone.

### [2026-06-13 05:36] - secondary_claims
- Job `5e70be3e-542` completed the full six-task CPU rerun in the container after the duplicate-ID fix.
- Regenerated method artifacts are label-free and have unique composite IDs for every configured task.
- `python validate.py --compare` passed in the job, so the reproduction remains complete at `secondary_claims`.

### [2026-06-13 06:13] - secondary_claims
- Final verification removed an unrun Banking77 extension from scripts, scoring, and documentation so the gym only exposes completed experiments.
- Verified all download URLs return HTTP 200, no committed code references `shared/`, and `eval/` remains independent from `method/`.
- `python validate.py --compare`, shell syntax checks, and Python bytecode compilation all pass; milestone remains `secondary_claims`.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 20m | **GPU**: 2.0h
- **Jobs**: 12 total (10 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 04:52] - core_claim_plus
- Confirmed the existing six-task STS-family reproduction validates with `python validate.py --compare`.
- Tightened the artifact contract so method and baseline outputs no longer need to carry gold similarity labels; evaluation now owns labels for configured tasks.
- Kept the milestone at `core_claim_plus` because this turn improves benchmark hygiene rather than adding a new paper result.

### [2026-06-13 04:54] - secondary_claims
- Audited `method/`, `eval/`, scripts, scoring, and documentation after continuation.
- Restored `secondary_claims`: the released EmbeddingGemma GGUF method reproduces the compact-model inference claim on six paper-reported STS-family tasks and the evaluator also measures the paper's 128-dimensional truncation robustness claim.
- Existing ignored output artifacts still contain legacy `score` fields, so a CPU regeneration job is being submitted to refresh them under the label-free artifact contract.

### [2026-06-13 05:19] - secondary_claims
- Reviewed job `d5798f75-874`: the container run completed all six label-free artifacts, but STSBenchmark was mis-scored because raw source IDs are duplicated in that dataset.
- Fixed dataset IDs to use stable composite row IDs and tightened evaluator compatibility handling for legacy source-ID artifacts.
- Local validation restores STSBenchmark to 84.86 Spearman at 768 dimensions and 84.15 at 128 dimensions, preserving the `secondary_claims` milestone.

### [2026-06-13 05:36] - secondary_claims
- Job `5e70be3e-542` completed the full six-task CPU rerun in the container after the duplicate-ID fix.
- Regenerated method artifacts are label-free and have unique composite IDs for every configured task.
- `python validate.py --compare` passed in the job, so the reproduction remains complete at `secondary_claims`.

### [2026-06-13 06:13] - secondary_claims
- Final verification removed an unrun Banking77 extension from scripts, scoring, and documentation so the gym only exposes completed experiments.
- Verified all download URLs return HTTP 200, no committed code references `shared/`, and `eval/` remains independent from `method/`.
- `python validate.py --compare`, shell syntax checks, and Python bytecode compilation all pass; milestone remains `secondary_claims`.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: error
- **Working time**: 24m | **GPU**: 0.0h
- **Jobs**: 12 total (10 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 04:52] - core_claim_plus
- Confirmed the existing six-task STS-family reproduction validates with `python validate.py --compare`.
- Tightened the artifact contract so method and baseline outputs no longer need to carry gold similarity labels; evaluation now owns labels for configured tasks.
- Kept the milestone at `core_claim_plus` because this turn improves benchmark hygiene rather than adding a new paper result.

### [2026-06-13 04:54] - secondary_claims
- Audited `method/`, `eval/`, scripts, scoring, and documentation after continuation.
- Restored `secondary_claims`: the released EmbeddingGemma GGUF method reproduces the compact-model inference claim on six paper-reported STS-family tasks and the evaluator also measures the paper's 128-dimensional truncation robustness claim.
- Existing ignored output artifacts still contain legacy `score` fields, so a CPU regeneration job is being submitted to refresh them under the label-free artifact contract.

### [2026-06-13 05:19] - secondary_claims
- Reviewed job `d5798f75-874`: the container run completed all six label-free artifacts, but STSBenchmark was mis-scored because raw source IDs are duplicated in that dataset.
- Fixed dataset IDs to use stable composite row IDs and tightened evaluator compatibility handling for legacy source-ID artifacts.
- Local validation restores STSBenchmark to 84.86 Spearman at 768 dimensions and 84.15 at 128 dimensions, preserving the `secondary_claims` milestone.

### [2026-06-13 05:36] - secondary_claims
- Job `5e70be3e-542` completed the full six-task CPU rerun in the container after the duplicate-ID fix.
- Regenerated method artifacts are label-free and have unique composite IDs for every configured task.
- `python validate.py --compare` passed in the job, so the reproduction remains complete at `secondary_claims`.

### [2026-06-13 06:13] - secondary_claims
- Final verification removed an unrun Banking77 extension from scripts, scoring, and documentation so the gym only exposes completed experiments.
- Verified all download URLs return HTTP 200, no committed code references `shared/`, and `eval/` remains independent from `method/`.
- `python validate.py --compare`, shell syntax checks, and Python bytecode compilation all pass; milestone remains `secondary_claims`.

</details>


---

# Reproduction Milestones

**Current: secondary_claims**
