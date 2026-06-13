# Research Direction

## Research Problem

This benchmark studies compact general-purpose text embeddings. The goal is to improve semantic representations while staying in a deployment-friendly size regime.

## Core Contribution

The paper's contribution is an efficient embedding-model recipe for a small Transformer-based encoder family. Improvements should target embedding quality, dimensional robustness, or compact deployment within that same problem setting.

## Approach Scope

In-bounds work includes changing the embedding training recipe, distillation signals, pooling strategy, dimensional learning strategy, data mixture, model merging strategy, or quantization-aware treatment while keeping the result a compact text embedding model.

## Out of Bounds

Using a larger-than-500M embedding model, calling paid/proprietary embedding APIs, converting the task into a cross-encoder reranking problem, or using test labels to tune the system is out of scope.
