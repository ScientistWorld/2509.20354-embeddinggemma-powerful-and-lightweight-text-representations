# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification
- Stopping at `core_claim`: the actual released EmbeddingGemma model runs end-to-end on the complete reported STSBenchmark task, produces scores close to the paper's value, and includes compactness and 128-dimensional truncation metrics. Higher milestones would require implementing substantially more of the MTEB benchmark suite.
