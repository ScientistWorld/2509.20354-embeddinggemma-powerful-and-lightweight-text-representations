# Experiment Overview

## stsbenchmark_semantic_similarity

This experiment tests whether a compact embedding system captures graded semantic similarity between English sentence pairs. It also records size and dimensionality constraints so improvements cannot come only from using a much larger model or output representation.

## sickr_semantic_relatedness

This experiment tests whether the same compact embedding system transfers to another English sentence-pair relatedness benchmark. It uses the same quality and compactness metrics as STSBenchmark, giving future agents a second task surface rather than a single benchmark point.

## sts12_semantic_similarity

This experiment evaluates sentence-pair semantic similarity on the STS12 benchmark, adding coverage over an older English STS evaluation set.

## sts13_semantic_similarity

This experiment evaluates sentence-pair semantic similarity on the STS13 benchmark, adding another paper-reported English STS setting.

## sts14_semantic_similarity

This experiment evaluates sentence-pair semantic similarity on the STS14 benchmark, expanding the benchmark suite beyond a single STS year.

## sts15_semantic_similarity

This experiment evaluates sentence-pair semantic similarity on the STS15 benchmark, further testing whether the compact embedding behavior is consistent across English STS tasks.

## banking77_classification

This experiment evaluates whether compact embeddings separate fine-grained customer-service intents well enough for a supervised classifier trained on frozen representations. It adds a classification task type to the gym, alongside the existing sentence-similarity tasks, while continuing to record compactness and truncated-embedding constraints.
