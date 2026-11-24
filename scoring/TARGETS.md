# Evaluation Targets

Every number is computed by `scripts/evaluate_test.sh` (hidden slice, `scoring/scores_test.json`) and
`scripts/evaluate_train.sh` (visible slice, `scoring/scores_train.json`) from vectors the evaluator
produces itself by running the submitted `outputs/<method>/model.json`.

## Primary: English semantic similarity

`stsbenchmark_semantic_similarity`, `sickr_semantic_relatedness`, `sts12_semantic_similarity`,
`sts13_semantic_similarity`, `sts14_semantic_similarity`, `sts15_semantic_similarity`
(weight 0.1 each). The paper reports 88.16 / 81.37 / 79.32 / 86.42 / 83.67 / 89.35.

- **Metric**: `spearman_768` (higher is better)

## Primary: multilingual semantic similarity

`sts17_multilingual_similarity` (weight 0.2), mean over 11 language pairs. The paper reports 84.42.

- **Metric**: `spearman_768` (higher is better)

## Primary: general-purpose use beyond similarity

`banking77_classification` (weight 0.2), mean accuracy of the evaluator's 10 few-shot linear probes
(MTEB protocol: 8 training texts per intent per probe). The paper reports 91.45.

- **Metric**: `accuracy_768` (higher is better)

## Secondary: truncated-embedding quality

The same experiments with only the first 128 dimensions of each embedding: `spearman_128` and
`accuracy_128` (coefficient 0.5 in every experiment). The paper reports small aggregate drops at 128
dimensions (e.g. English STS 83.6 → 83.3).

## Constraint: compact model budget (enforced, not scored)

At most 500M parameters (GGUF tensors + projection), at most 1 GB of model files, output dimension
in [128, 768], finite vectors. The evaluator measures these from the files and vectors; a violating
method gets the worst value of every metric in every experiment. Measured values are reported under
`_constraints` in the score files.
