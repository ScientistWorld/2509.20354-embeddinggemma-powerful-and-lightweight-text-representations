# Progress

## What Works

- Read the EmbeddingGemma paper and identified the core claim: strong text embeddings under a compact model budget.
- Implemented a method runner using the public `ggml-org/embeddinggemma-300M-GGUF` Q8 conversion of the released EmbeddingGemma model.
- Implemented a reusable STSBenchmark evaluator that reads embedding artifacts and does not import from `method/`.
- Added a hashing baseline to verify the evaluation task is non-trivial.
- Packaged `scripts/reproduce.sh` so it runs the baseline, runs the method, and writes the paper-comparable method score.
- Extended the same method/evaluation format to SICK-R, a second paper-reported MTEB English sentence relatedness task.
- Expanded the reusable method/evaluation format to STS12, STS13, STS14, and STS15, giving six paper-reported English STS-style tasks in the gym.
- Continued audit confirmed `eval/` does not import from `method/`, `scores.json` is computed from artifacts, and the reproduced values are numerically plausible against `reference.json`.

## Results

- Job `85a32e0d-c1e` failed before running experiments: `baseline/hash_sts_baseline.py` could not import `data.stsbenchmark` because script execution did not put the workspace root on `PYTHONPATH`.
- Job `0873485c-97d` completed a 128-pair STSBenchmark smoke test. EmbeddingGemma GGUF reached 86.57 Spearman at 768 dimensions and 86.17 at 128 dimensions; the hash baseline reached 19.28 at 768 dimensions and -21.34 at 128 dimensions.
- Job `69c2a1fe-0a7` completed the full STSBenchmark test split. EmbeddingGemma GGUF reached 84.86 Spearman at 768 dimensions and 84.15 at 128 dimensions on all 1,379 pairs. The paper reports 88.16 on STSBenchmark and 83.3 for the English STS task type at 128 dimensions.
- Re-scoring the full-run hash baseline artifact gives 47.94 Spearman at 768 dimensions and 14.91 at 128 dimensions, confirming the task is non-trivial and the method's result is not within baseline noise.
- Job `c03c3375-521` completed SICK-R. EmbeddingGemma GGUF reached 80.17 Spearman at 768 dimensions and 79.53 at 128 dimensions on all 9,927 pairs. The paper reports 81.37 on SICK-R.
- Job `28b96661-9c7` completed four more paper-reported English STS tasks:
  - STS12: 74.76 Spearman at 768 dimensions and 75.36 at 128 dimensions on 3,108 pairs; paper reports 79.32 at 768 dimensions.
  - STS13: 83.38 Spearman at 768 dimensions and 80.61 at 128 dimensions on 1,500 pairs; paper reports 86.42 at 768 dimensions.
  - STS14: 79.06 Spearman at 768 dimensions and 77.57 at 128 dimensions on 3,750 pairs; paper reports 83.67 at 768 dimensions.
  - STS15: 87.59 Spearman at 768 dimensions and 86.88 at 128 dimensions on 3,000 pairs; paper reports 89.35 at 768 dimensions.
- `python validate.py --compare` passes with all six reproduced experiments and confirms evaluation separation from `method/`.
- Updated the evaluator so newly generated method artifacts omit gold labels and `eval/` reloads labels by task/id. Legacy artifacts with embedded `score` remain supported.
- Continuation audit restored the milestone to `secondary_claims` because the environment measures both the core compact-model quality claim and the secondary low-dimensional truncation claim (`spearman_128`) across the six configured tasks.
- Job `d5798f75-874` completed all six tasks with label-free method artifacts, but initially produced a false STSBenchmark score of 52.88 because raw STSBenchmark `sid` values are duplicated. After fixing row IDs and evaluator compatibility handling, local re-evaluation restores STSBenchmark to 84.86 Spearman at 768 dimensions and 84.15 at 128 dimensions.
- Job `5e70be3e-542` reran the full CPU reproduction inside the container after the duplicate-ID fix. It regenerated all six method artifacts without embedded gold labels, verified unique composite IDs for each task, and passed `python validate.py --compare` with the restored STSBenchmark score.
- Added Banking77Classification as a new paper-reported MTEB English task type. The dataset is downloaded from `mteb/banking77`; the method writes frozen train/test embeddings and `eval/` fits a deterministic logistic-regression classifier without importing from `method/`.

## Remaining

- Reproduce more of the paper's full MTEB English table beyond STS-style tasks.
- Run the new Banking77Classification CPU reproduction job and compare its accuracy against the paper's 91.45 reference.
- Add multilingual and code retrieval experiments.
- Compare against the official bf16 checkpoint if license-gated access becomes available.
- Reproduce more training and ablation claims; the current environment validates released-model inference behavior, compactness constraints, and low-dimensional truncation behavior.

## Issues

- The official `google/embeddinggemma-300m` Hugging Face safetensors repository is gated behind Gemma license acceptance. Unauthenticated `curl -I` returned 401.
- Fixed a container runtime import issue by making `scripts/*.sh` compute `ROOT_DIR` and export it via `PYTHONPATH`.
- The reproduced 768-dimensional STSBenchmark score is below the paper value by 3.30 points, plausibly due to using the public Q8 GGUF conversion rather than the official bf16 checkpoint and MTEB's exact evaluation wrapper.
- Local login-node Python is missing `numpy`, so direct baseline execution outside the container fails. Container setup installs the required packages; evaluator-only checks run locally.
- Existing root `README.md` and `manifest.json` are character devices despite git tracking regular blobs. They were pre-existing and unrelated to the reproduction path, so they were left unchanged.
- Job `d5798f75-874` exposed that STSBenchmark `sid` values are duplicated in the MTEB JSONL source. Using raw `sid` as the output ID caused label-free evaluation to overwrite reference labels. This is fixed by using `index:source_id` composite IDs in `data/stsbenchmark.py` and by making `eval/evaluate_embeddings.py` support only order-matching legacy source-ID artifacts.
- The final regenerated artifacts under `outputs/` are ignored by git as intended; the committed reproduction is the code, scripts, and `scoring/scores.json` output contract.

## Deviations from Paper

- The paper reports bf16 and quantized checkpoints from the official released model. This reproduction uses the public ungated GGUF Q8 conversion from `ggml-org/embeddinggemma-300M-GGUF` because the official safetensors are gated in this environment. This preserves the released EmbeddingGemma model computation but changes the runtime format and exact quantization artifact.
