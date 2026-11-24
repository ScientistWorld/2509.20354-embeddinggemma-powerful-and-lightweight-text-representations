# Research Direction

## Research Problem

This benchmark studies compact general-purpose text embeddings: models of at most 500M parameters
whose vectors capture meaning across languages and task types, and stay useful when truncated to
128 dimensions.

## Research Goal

Raise held-out embedding quality (English and multilingual similarity, classification), at full
and truncated dimension, within the same size budget.

## Approach Scope

In bounds: anything that produces a better embedding model under the contract — continued training
or distillation of the provided checkpoint, new training objectives, data selection, weight
averaging, quantisation-aware training, architecture changes, pooling, task prompts, and learned
linear output maps — fitted on the visible slice and on public non-test data.

## Out of Bounds

Models over the budget; paid or proprietary embedding APIs; substituting a different pretrained
embedding model; training or selecting on the public test splits of the evaluation datasets;
anything that relies on a component other than the submitted model to produce the vectors.
