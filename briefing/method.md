# Paper's Method

## Key Contribution

EmbeddingGemma is a 308M-parameter text embedding model designed to provide strong general-purpose embeddings under a small memory and parameter budget.

## Approach

The model is an encoder-only Transformer adapted from Gemma 3. The paper first adapts a decoder-only Gemma 3 checkpoint into an encoder-decoder model with a UL2/T5Gemma-style objective, then initializes the embedding model from the encoder. Inputs are encoded with bidirectional attention, mean pooled, and passed through projection layers to produce 768-dimensional embeddings.

Training combines hardness-weighted contrastive learning with in-batch negatives, a spread-out regularizer that encourages embeddings to use the space well, and geometric embedding distillation from a stronger teacher. Matryoshka Representation Learning applies losses to overlapping output prefixes so 512, 256, and 128-dimensional embeddings remain useful. The final released model is produced by unweighted model souping over finetuned checkpoints trained on different optimized data mixtures.

## Main Claims

The primary claim is that a sub-500M parameter embedding model can reach state-of-the-art quality for its size across MTEB multilingual, English, and code benchmarks.

Secondary claims are that the model remains useful under lower-dimensional embedding truncation and quantized weights, and that encoder-decoder initialization, mean pooling, and model souping each contribute to the reported quality.

## Reproduction in this gym

Retraining is out of reach (~2.1T tokens), so the reference is the released 308M checkpoint, run the way
the paper evaluates it (Section 4.2): the public `ggml-org/embeddinggemma-300M-GGUF` Q8_0 conversion (the
only public GGUF that keeps the 768→3072→768 projection head; Q8_0 is int8 per-block, the paper's Table 1
"int8" setting), its own mean pooling, a 512-token context, and the model-card task prompts
`task: sentence similarity | query: ` (similarity) and `task: classification | query: ` (classification).
`method/run_embeddinggemma_gguf.py` writes this as `outputs/embeddinggemma_gguf/model.json`.
