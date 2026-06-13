# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 04:18] - core_claim
- Audited the prior workspace after milestone reset to `method_runs`.
- Confirmed the implementation uses the released EmbeddingGemma model artifact for real embedding computation, the evaluator reads saved artifacts independently, and `python validate.py --compare` passes for STSBenchmark.
- Added SICK-R as a second paper-reported MTEB English STS-style task; job pending to compute the new artifact before claiming `core_claim_plus`.

### [2026-06-13 04:15] - method_runs
- Ran the released EmbeddingGemma 300M GGUF Q8 model end-to-end on STSBenchmark artifacts.
- Wrote reusable embedding JSONL outputs and evaluated them without importing from `method/`.

### [2026-06-13 04:25] - core_claim
- Completed the full STSBenchmark test split with 1,379 sentence pairs.
- Reproduced the core compact-embedding claim on one MTEB task: EmbeddingGemma Q8 reached 84.86 Spearman at 768 dimensions and 84.15 with the first 128 dimensions, while the hash baseline was far lower.
- Included compactness constraints in scoring: 308M parameters, 318 MB Q8 GGUF artifact, 768-dimensional full embeddings, and 128-dimensional truncated scoring.

## Stop Justification
- Not stopped. SICK-R expansion is pending a compute job.
