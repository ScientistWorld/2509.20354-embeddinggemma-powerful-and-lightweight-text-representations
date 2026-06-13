# Progress

## What Works

- Read the EmbeddingGemma paper and identified the core claim: strong text embeddings under a compact model budget.
- Implemented a method runner using the public `ggml-org/embeddinggemma-300M-GGUF` Q8 conversion of the released EmbeddingGemma model.
- Implemented a reusable STSBenchmark evaluator that reads embedding artifacts and does not import from `method/`.
- Added a hashing baseline to verify the evaluation task is non-trivial.

## Results

- Job `85a32e0d-c1e` failed before running experiments: `baseline/hash_sts_baseline.py` could not import `data.stsbenchmark` because script execution did not put the workspace root on `PYTHONPATH`.
- Job `0873485c-97d` completed a 128-pair STSBenchmark smoke test. EmbeddingGemma GGUF reached 86.57 Spearman at 768 dimensions and 86.17 at 128 dimensions; the hash baseline reached 19.28 at 768 dimensions and -21.34 at 128 dimensions.
- The next submitted job will run the full STSBenchmark test split (`LIMIT=0`) to test the core claim against the paper's reported 88.16 STSBenchmark Spearman.

## Remaining

- Run the full STSBenchmark test split.
- Compare reproduced STS Spearman against the paper's reported STSBenchmark score of 88.16.
- If the result supports the claim, update the milestone to `core_claim`; otherwise debug inference, prompt handling, or artifact generation.

## Issues

- The official `google/embeddinggemma-300m` Hugging Face safetensors repository is gated behind Gemma license acceptance. Unauthenticated `curl -I` returned 401.
- Fixed a container runtime import issue by making `scripts/*.sh` compute `ROOT_DIR` and export it via `PYTHONPATH`.

## Deviations from Paper

- The paper reports bf16 and quantized checkpoints from the official released model. This reproduction uses the public ungated GGUF Q8 conversion from `ggml-org/embeddinggemma-300M-GGUF` because the official safetensors are gated in this environment. This preserves the released EmbeddingGemma model computation but changes the runtime format and exact quantization artifact.
