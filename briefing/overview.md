# Overview

- **Paper ID:** 2509.20354
- **Title:** EmbeddingGemma: Powerful and Lightweight Text Representations
- **Domain:** Natural Language Processing / Text Embeddings
- **TL;DR:** The paper introduces a compact 308M-parameter embedding model that achieves strong MTEB performance for its size and remains robust under truncation and quantization.

## Short Summary

EmbeddingGemma targets the quality-efficiency tradeoff in text embeddings. It adapts Gemma 3 into an encoder-style embedding model, trains with contrastive learning, spread-out regularization, teacher embedding matching, Matryoshka losses, and model souping. The released model is evaluated across multilingual, English, code, and cross-lingual retrieval benchmarks.

## Key Results

- STSBenchmark result reported in the paper: 88.16.
- MTEB multilingual mean task/type: 61.15 / 54.31 for the bf16 checkpoint.
- The paper reports strong aggregate quality even at 128 output dimensions.
