# Evaluation Targets

## Primary: stsbenchmark_semantic_similarity

Tests whether compact text embeddings preserve sentence-level semantic similarity on a standard MTEB English task.

- **Metric**: `spearman_768` (higher is better)
- **How to run**: `bash scripts/reproduce.sh` followed by `bash scripts/evaluate.sh`

## Primary: sickr_semantic_relatedness

Tests whether compact text embeddings preserve sentence-level semantic relatedness on a second paper-reported MTEB English task.

- **Metric**: `spearman_768` (higher is better)
- **How to run**: `bash scripts/reproduce.sh` followed by `bash scripts/evaluate.sh`

## Primary: sts12_semantic_similarity, sts13_semantic_similarity, sts14_semantic_similarity, sts15_semantic_similarity

Tests whether the same compact embedding model reproduces additional paper-reported English STS task results.

- **Metric**: `spearman_768` (higher is better)
- **How to run**: `bash scripts/reproduce.sh` followed by `bash scripts/evaluate.sh`

## Primary: banking77_classification

Tests whether compact embeddings support supervised intent classification on a paper-reported English MTEB classification task.

- **Metric**: `accuracy_768` (higher is better)
- **How to run**: `bash scripts/reproduce.sh` followed by `bash scripts/evaluate.sh`

## Constraint: compact_model_budget

Checks whether quality is achieved within the small-model regime targeted by the paper.

- **Metrics**: `param_count_M`, `model_size_MB`, and `embedding_dim` (lower is better for fixed or better quality)
- **How to run**: included in `bash scripts/evaluate.sh` for each experiment

## Constraint: truncated_embedding_quality

Checks whether the same embeddings remain useful when scored using only the first 128 dimensions.

- **Metrics**: `spearman_128` for STS tasks and `accuracy_128` for Banking77 (higher is better)
- **How to run**: included in `bash scripts/evaluate.sh` for each experiment
