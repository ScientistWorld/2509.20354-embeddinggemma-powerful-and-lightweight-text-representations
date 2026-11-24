# Evaluation

## What a submission is

A submission is a directory `outputs/<name>/` holding `model.json`, a description of a text-embedding
model that the evaluator runs itself:

```json
{
  "backend": "gguf",
  "model": "path/to/model.gguf",
  "pooling": "model",
  "prompts": {"sts": "...", "classification": "..."},
  "projection": "projection.npy",
  "projection_bias": "bias.npy"
}
```

- `model`: a single-file GGUF model that llama.cpp (llama-cpp-python 0.3.28, CPU) can load in embedding
  mode. Paths are relative to the method directory, else to the workspace root.
- `pooling`: `model` (the pooling stored in the GGUF), `mean`, `cls` or `last`.
- `prompts`: optional text prefixes, one for similarity tasks and one for classification tasks
  (at most 128 characters each; `default` applies to both).
- `projection` / `projection_bias`: optional `.npy` float arrays, a `(d_in, d_out)` matrix and a
  `(d_out,)` bias applied to every pooled output vector (`x @ P + b`).
- `{"backend": "hash_bow", "dim": 768}` is a built-in lexical reference point (hashed bag of words).

Any other key in `model.json` is ignored. The evaluator embeds every text with a 512-token context
(longer inputs are truncated), computes all scores from the vectors it produced, and never reads
anything else the method wrote. Every directory under `outputs/` is scored. Each distinct
(model file, pooling, prompts) is embedded once per run, CPU only: about 30k texts on the hidden
slice and 20k on the visible slice, roughly 12 minutes on 8 cores for a 300M model.

## Constraints (checked by the evaluator)

A submission that violates any of these gets the worst value of every metric in every experiment
(Spearman −100, accuracy 0):

- at most **500M parameters**, counted from the tensors stored in the GGUF plus the projection;
- model files (GGUF + projection + bias) at most **1 GB** in total (500M parameters at 16 bits);
- output dimension between **128 and 768**, the same for every text;
- finite embeddings, a loadable model, a valid `model.json`.

## Experiments and metrics

| experiment | data | metric (×100) | weight |
|---|---|---|---|
| `stsbenchmark_semantic_similarity` | STSBenchmark sentence pairs | Spearman(cosine, gold) | 0.1 |
| `sickr_semantic_relatedness` | SICK-R sentence pairs | Spearman(cosine, gold) | 0.1 |
| `sts12_semantic_similarity` … `sts15_semantic_similarity` | STS 2012–2015 pairs | Spearman(cosine, gold) | 0.1 each |
| `sts17_multilingual_similarity` | STS17, 11 language pairs (ar-ar, en-ar, en-de, en-en, en-tr, es-en, es-es, fr-en, it-en, ko-ko, nl-en) | mean over language pairs of Spearman(cosine, gold) | 0.2 |
| `banking77_classification` | Banking77 intents (77 classes) | accuracy of a fixed logistic-regression probe | 0.2 |

Every experiment reports the metric twice: on the full output vector (`spearman_768`,
`accuracy_768`, coefficient 1.0) and on its first 128 dimensions only (`spearman_128`,
`accuracy_128`, coefficient 0.5). Higher is better for all of them.

The classification probe is fixed by the evaluator and follows MTEB: multinomial logistic
regression (C = 1, 100 deterministic L-BFGS iterations) on unit-normalised embeddings, trained 10
times on 8 texts per intent drawn (fixed seed) from the Banking77 texts marked `probe` in
`data/banking77/train.jsonl`; the score is the mean accuracy of the 10 probes on held-out texts.

## Visible and hidden slices

- `data/sts/<task>.jsonl` (with gold scores) and `data/banking77/train.jsonl` are the visible slice;
  use them freely to develop and fit. `bash scripts/evaluate_train.sh` (or `scripts/evaluate.sh`)
  scores every method under `outputs/` on it and writes `scoring/scores_train.json`.
- The hidden test scores the same experiments on held-out sentence pairs (about 60% of each STS test
  set; no sentence of a held-out pair occurs anywhere in the visible slice, across all tasks) and on
  the held-out Banking77 test texts, with the same probe-fitting texts. Its numbers are written to
  `scoring/scores_test.json`.

## Running

```bash
bash scripts/download.sh          # login node: fetch the model weights
bash scripts/reproduce.sh         # job: write the reference spec, score it on both slices
bash scripts/baseline.sh          # optional: add the lexical baseline under outputs/
bash scripts/evaluate_train.sh    # score everything under outputs/ on the visible slice
```

The reference values in `scoring/reference.json` are the paper's reported numbers for the full test
sets; `scoring/scores_test.json` holds the gym's own measurement of the reference on the hidden slice.
