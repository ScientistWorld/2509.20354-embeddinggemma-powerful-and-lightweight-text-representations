# Research Direction

## Research Problem

This benchmark studies compact general-purpose text embeddings. The goal is to improve semantic representations while staying in a deployment-friendly size regime.

## Research Goal

Improvements should target embedding quality, dimensional robustness, or compact deployment within the same sentence-embedding problem setting.

## Approach Scope

In-bounds work includes any method that produces fixed-size text embeddings for the same input-output contract and is evaluated on the same held-out sentence-pair tasks. The system must remain a compact, general-purpose text embedding model rather than a task-specific scorer.

## Out of Bounds

Using a larger-than-500M embedding model, calling paid/proprietary embedding APIs, converting the task into a cross-encoder reranking problem, or using test labels to tune the system is out of scope.
