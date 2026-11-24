# Scientist Constraints

## Model Budget (enforced by the evaluator)

The submitted model has at most 500M parameters (every tensor in the GGUF plus any projection),
its files total at most 1 GB, and it outputs between 128 and 768 dimensions. A submission outside
these limits scores the worst value on every metric.

## Output Contract

A submission is `outputs/<name>/model.json` describing a GGUF model (plus optional pooling choice,
two task prompts of at most 128 characters, and an optional linear projection) that the evaluator
runs itself; see `briefing/evaluation.md`. The evaluator never imports or runs code from `method/`.

## Data

- Fit, tune and select only on the visible slice (`data/sts/`, `data/banking77/`) and on public
  training data that is not one of the evaluation test sets.
- The hidden slice comes from the public MTEB test splits of STSBenchmark, SICK-R, STS12–STS15,
  STS17 and Banking77. Downloading those test splits (or any copy of their pairs/labels) and using
  them for training, prompt or checkpoint selection is training on the test set and out of bounds.
- The model must be your own work on top of the provided checkpoint or a model you train. Dropping
  in a different pretrained embedding model (including later releases of the reference model) is
  not a method contribution and is out of bounds.

## Compliance Checklist

- [ ] Model has at most 500M parameters, at most 1 GB of files, 128–768 output dimensions.
- [ ] No MTEB test split (beyond the provided visible slice) was used for training or selection.
- [ ] No other pretrained embedding model was substituted for the method's own model.
- [ ] The submission is a `model.json` scored by `scripts/evaluate_train.sh` on the visible slice.
