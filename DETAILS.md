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

Can a compact text-embedding model (at most 500M parameters) produce high-quality general-purpose
sentence representations, across languages and task types, that stay useful when the vectors are
truncated to a small number of dimensions?

## Why It Matters

Dense text embeddings power semantic search, retrieval, clustering, classification, and similarity
scoring. Smaller models reduce memory, latency, and deployment cost (on-device and offline use),
but they often lose accuracy on broad multilingual and multi-domain benchmarks. Shorter vectors cut
storage and search cost further.

## Success Criteria

A better solution scores higher on held-out semantic-similarity data (English, and cross-lingual /
non-English pairs) and on a classification task whose classifier is fixed by the evaluator, both with
full vectors and with their first 128 dimensions, while staying within 500M parameters, 1 GB of model
files, and at most 768 output dimensions.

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

## Reproduction in this gym

Retraining is out of reach (~2.1T tokens), so the reference is the released 308M checkpoint, run the way
the paper evaluates it (Section 4.2): the public `ggml-org/embeddinggemma-300M-GGUF` Q8_0 conversion (the
only public GGUF that keeps the 768→3072→768 projection head; Q8_0 is int8 per-block, the paper's Table 1
"int8" setting), its own mean pooling, a 512-token context, and the model-card task prompts
`task: sentence similarity | query: ` (similarity) and `task: classification | query: ` (classification).
`method/run_embeddinggemma_gguf.py` writes this as `outputs/embeddinggemma_gguf/model.json`.

---

# Evaluation

## What a submission is

A submission is a directory `outputs/<name>/` holding `model.json`, a description of a text-embedding
model that the evaluator runs itself:

```json
{
  "backend": "gguf",
  "model": "path/to/model.gguf",
  "pooling": "model",
  "prompts": {"sts": "...", "classification": "..."},
  "projection": "projection.npy",
  "projection_bias": "bias.npy"
}
```

- `model`: a single-file GGUF model that llama.cpp (llama-cpp-python 0.3.28, CPU) can load in embedding
  mode. Paths are relative to the method directory, else to the workspace root.
- `pooling`: `model` (the pooling stored in the GGUF), `mean`, `cls` or `last`.
- `prompts`: optional text prefixes, one for similarity tasks and one for classification tasks
  (at most 128 characters each; `default` applies to both).
- `projection` / `projection_bias`: optional `.npy` float arrays, a `(d_in, d_out)` matrix and a
  `(d_out,)` bias applied to every pooled output vector (`x @ P + b`).
- `{"backend": "hash_bow", "dim": 768}` is a built-in lexical reference point (hashed bag of words).

Any other key in `model.json` is ignored. The evaluator embeds every text with a 512-token context
(longer inputs are truncated), computes all scores from the vectors it produced, and never reads
anything else the method wrote. Every directory under `outputs/` is scored. Each distinct
(model file, pooling, prompts) is embedded once per run, CPU only: about 30k texts on the hidden
slice and 20k on the visible slice, roughly 12 minutes on 8 cores for a 300M model.

## Constraints (checked by the evaluator)

A submission that violates any of these gets the worst value of every metric in every experiment
(Spearman −100, accuracy 0):

- at most **500M parameters**, counted from the tensors stored in the GGUF plus the projection;
- model files (GGUF + projection + bias) at most **1 GB** in total (500M parameters at 16 bits);
- output dimension between **128 and 768**, the same for every text;
- finite embeddings, a loadable model, a valid `model.json`.

## Experiments and metrics

| experiment | data | metric (×100) | weight |
|---|---|---|---|
| `stsbenchmark_semantic_similarity` | STSBenchmark sentence pairs | Spearman(cosine, gold) | 0.1 |
| `sickr_semantic_relatedness` | SICK-R sentence pairs | Spearman(cosine, gold) | 0.1 |
| `sts12_semantic_similarity` … `sts15_semantic_similarity` | STS 2012–2015 pairs | Spearman(cosine, gold) | 0.1 each |
| `sts17_multilingual_similarity` | STS17, 11 language pairs (ar-ar, en-ar, en-de, en-en, en-tr, es-en, es-es, fr-en, it-en, ko-ko, nl-en) | mean over language pairs of Spearman(cosine, gold) | 0.2 |
| `banking77_classification` | Banking77 intents (77 classes) | accuracy of a fixed logistic-regression probe | 0.2 |

Every experiment reports the metric twice: on the full output vector (`spearman_768`,
`accuracy_768`, coefficient 1.0) and on its first 128 dimensions only (`spearman_128`,
`accuracy_128`, coefficient 0.5). Higher is better for all of them.

The classification probe is fixed by the evaluator and follows MTEB: multinomial logistic
regression (C = 1, 100 deterministic L-BFGS iterations) on unit-normalised embeddings, trained 10
times on 8 texts per intent drawn (fixed seed) from the Banking77 texts marked `probe` in
`data/banking77/train.jsonl`; the score is the mean accuracy of the 10 probes on held-out texts.

## Visible and hidden slices

- `data/sts/<task>.jsonl` (with gold scores) and `data/banking77/train.jsonl` are the visible slice;
  use them freely to develop and fit. `bash scripts/evaluate_train.sh` (or `scripts/evaluate.sh`)
  scores every method under `outputs/` on it and writes `scoring/scores_train.json`.
- The hidden test scores the same experiments on held-out sentence pairs (about 60% of each STS test
  set; no sentence of a held-out pair occurs anywhere in the visible slice, across all tasks) and on
  the held-out Banking77 test texts, with the same probe-fitting texts. Its numbers are written to
  `scoring/scores_test.json`.

## Running

```bash
bash scripts/download.sh          # login node: fetch the model weights
bash scripts/reproduce.sh         # job: write the reference spec, score it on both slices
bash scripts/baseline.sh          # optional: add the lexical baseline under outputs/
bash scripts/evaluate_train.sh    # score everything under outputs/ on the visible slice
```

The reference values in `scoring/reference.json` are the paper's reported numbers for the full test
sets; `scoring/scores_test.json` holds the gym's own measurement of the reference on the hidden slice.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 25m | **GPU**: 1.2h
- **Jobs**: 15 total (11 completed, 2 failed)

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

### [2026-11-26] - secondary_claims (final hardening)
- The hidden test now runs the submitted model itself on held-out texts (component-disjoint across all STS
  tasks), enforces the 500M-parameter / 1 GB / 768-dim budget, and scores only quality (full and 128-d).
- Reference restored to the paper's evaluation protocol (model-card prompts): hidden-test Spearman
  STSB 87.93, SICK-R 82.68, STS12 79.28, STS13 84.28, STS14 84.19, STS15 87.84, STS17 86.08, Banking77
  accuracy 91.50 (paper 88.16 / 81.37 / 79.32 / 86.42 / 83.67 / 89.35 / 84.42 / 91.45).
- A visible-data linear adapter beats the reference by +1.94 [+1.72, +2.17] (composite); ablations and
  shortcuts score lower or fail. Details in `HARDENING.md`.

</details>


---

# Reproduction Milestones

**Current: secondary_claims**
