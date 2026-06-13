# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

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

## Stop Justification
- Stopped at `secondary_claims`. The environment is usable and validated on six paper-reported English STS tasks, but full reproduction would require substantially more MTEB coverage, multilingual/code tasks, training ablations, and official gated model artifacts.
