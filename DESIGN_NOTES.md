# Design Notes

Checked the train/test split, evaluator scripts, metric schema, and leakage patterns for the STS embedding gym. `scripts/evaluate_train.sh` points to `eval/train/` and writes `scoring/scores_train.json`; `scripts/evaluate_test.sh` points to `eval/test/`, filters to methods seen in train scores, and writes `scoring/scores_test.json`. Both scripts enumerate/discover artifacts instead of hardcoding a method name.

Changes made:
- Fixed a visible-complement split leak. The train slice now uses a visible 45% hash bucket, while the test slice is a private salted subset of examples outside that visible train bucket. This keeps train/test disjoint without letting future agents infer exact held-out membership from the train evaluator.
- Removed label trust from method artifacts in both split evaluators. Scores now come from `data/` reference rows by id instead of accepting an artifact-provided `score` field, closing a direct metric-gaming path.
- Added `balanced_band_spearman_768` and `balanced_band_spearman_128` to both split evaluators. These average rank correlation over low-score and high-score halves, making it harder to win by overfitting only the most common similarity range.
- Completed `scoring/reference.json` metric metadata. Every metric with a coefficient now has `higher_is_better`, `coefficient`, and `description`, and the new balanced-band metrics are included for every existing experiment.

Static checks run:
- `python -m json.tool scoring/reference.json`
- `bash -n scripts/evaluate_train.sh`
- `bash -n scripts/evaluate_test.sh`
- Python AST parse for `eval/train/evaluate_embeddings_split.py` and `eval/test/evaluate_embeddings_split.py`
- Schema check that all metric entries contain the required fields and experiment weights sum to 1.0
- Grep checks for train/test cross-imports, old complement split labels, artifact-score trust, hardcoded method names, and score stub files

Runtime concerns for the next iteration:
- `param_count_M`, `model_size_MB`, and `embedding_dim` are still read from artifact metadata. That is useful for method-agnostic evaluation, but a future method can under-report them unless the runner adds an independent artifact or model-inspection check.
- The private test slice is about 45% of each task after excluding visible-train examples. This should be enough for the listed STS tasks, but the runner should watch variance on the smaller STSBenchmark and STS13 slices.
- `eval/evaluate_embeddings.py` is the original full evaluation and still accepts artifact-provided `score` fields. I did not edit it because this iteration was scoped to the train/test split files and scripts, but future full-score cleanup should mirror the label-source hardening added here.
