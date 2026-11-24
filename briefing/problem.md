# Problem Definition

## Research Question

Can a compact text-embedding model (at most 500M parameters) produce high-quality general-purpose
sentence representations, across languages and task types, that stay useful when the vectors are
truncated to a small number of dimensions?

## Why It Matters

Dense text embeddings power semantic search, retrieval, clustering, classification, and similarity
scoring. Smaller models reduce memory, latency, and deployment cost (on-device and offline use),
but they often lose accuracy on broad multilingual and multi-domain benchmarks. Shorter vectors cut
storage and search cost further.

## Success Criteria

A better solution scores higher on held-out semantic-similarity data (English, and cross-lingual /
non-English pairs) and on a classification task whose classifier is fixed by the evaluator, both with
full vectors and with their first 128 dimensions, while staying within 500M parameters, 1 GB of model
files, and at most 768 output dimensions.
