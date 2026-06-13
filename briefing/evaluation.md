# Evaluation

## Metrics

The reproduction evaluates semantic textual similarity/relatedness on MTEB STSBenchmark, SICK-R, STS12, STS13, STS14, and STS15 test splits. For each sentence pair, a system writes two embedding vectors. Evaluation computes cosine similarity between the vectors and reports Spearman correlation with the human similarity score, multiplied by 100.

The evaluator also reports embedding dimensionality, parameter count, model artifact size, and evaluated pair count. Higher Spearman is better. Lower parameter count, lower model size, and lower embedding dimensionality are constraints, not primary benefit metrics.

## Baselines and Targets

The paper reports 88.16 on STSBenchmark, 81.37 on SICK-R, 79.32 on STS12, 86.42 on STS13, 83.67 on STS14, and 89.35 on STS15 for the proposed compact embedding model in its full MTEB English results. The paper also reports that 128-dimensional embeddings remain strong in aggregate MTEB English evaluation; this environment therefore evaluates both full embeddings and the first 128 dimensions.

The included baseline is a non-neural hashing bag-of-words embedder. It is not a paper baseline; it is included to verify that the STS task is non-trivial and that the evaluator reads method artifacts rather than generating scores internally.

## Evaluation Protocol

Run `scripts/reproduce.sh` to produce method and baseline artifacts, then call `scripts/evaluate.sh`. The evaluator reads JSONL files from `outputs/*/stsbenchmark_embeddings.jsonl` and writes `scoring/scores.json`.

By default, `scripts/evaluate.sh` scores the paper-comparable EmbeddingGemma artifacts for all configured STS-family tasks: STSBenchmark, SICK-R, STS12, STS13, STS14, and STS15. It can also score explicitly passed JSONL artifacts, such as the diagnostic hashing baseline.

Future systems should write the same artifact format: a metadata JSON line followed by one JSON object per sentence pair with `id`, `embedding1`, and `embedding2`. The evaluator owns the gold labels for the configured tasks; legacy artifacts that include `score` are still accepted.
