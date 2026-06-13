# Scientist Constraints

## Model Budget

Submissions must remain in the compact embedding setting: no more than 500M parameters for the embedding model being evaluated. The paper's central claim is quality in this small-model regime, so switching to a larger embedding model would not be a valid improvement.

## Evaluation Data

Submissions must evaluate on the provided `mteb/stsbenchmark-sts` test split downloaded by `scripts/download.sh`. The test labels must not be used for training, model selection, prompt tuning, or checkpoint selection.

## Output Contract

Submissions must write embedding artifacts in the same JSONL format consumed by `scripts/evaluate.sh`. Evaluation must score those artifacts without importing from the method implementation.

## Compliance Checklist

- [ ] Embedding model has at most 500M parameters.
- [ ] Evaluation uses the provided STSBenchmark test split.
- [ ] Test labels were not used for training or selection.
- [ ] Method writes artifacts consumed by `scripts/evaluate.sh`.
