# Progress

## What Works

- Read the EmbeddingGemma paper and identified the core claim: strong text embeddings under a compact model budget.
- Implemented a method runner using the public `ggml-org/embeddinggemma-300M-GGUF` Q8 conversion of the released EmbeddingGemma model.
- Implemented a reusable STSBenchmark evaluator that reads embedding artifacts and does not import from `method/`.
- Added a hashing baseline to verify the evaluation task is non-trivial.

## Results

No compute job has completed yet. The next submitted job will run the full STSBenchmark test split and write `scoring/scores.json`.

## Remaining

- Run the method and baseline inside the container.
- Compare reproduced STS Spearman against the paper's reported STSBenchmark score of 88.16.
- If the result supports the claim, update the milestone to `core_claim`; otherwise debug inference, prompt handling, or artifact generation.

## Issues

- The official `google/embeddinggemma-300m` Hugging Face safetensors repository is gated behind Gemma license acceptance. Unauthenticated `curl -I` returned 401.

## Deviations from Paper

- The paper reports bf16 and quantized checkpoints from the official released model. This reproduction uses the public ungated GGUF Q8 conversion from `ggml-org/embeddinggemma-300M-GGUF` because the official safetensors are gated in this environment. This preserves the released EmbeddingGemma model computation but changes the runtime format and exact quantization artifact.
