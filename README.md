# EmbeddingGemma: Powerful and Lightweight Text Representations

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2509.20354"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2509.20354-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2509.20354](https://arxiv.org/abs/2509.20354) |
|:---|:---|
| **Domain** | Natural Language Processing / Text Embeddings |
| **TL;DR** | The paper introduces a compact 308M-parameter embedding model that achieves strong MTEB performance for its size and remains robust under truncation and quantization. |

## Summary

EmbeddingGemma targets the quality-efficiency tradeoff in text embeddings. It adapts Gemma 3 into an encoder-style embedding model, trains with contrastive learning, spread-out regularization, teacher embedding matching, Matryoshka losses, and model souping. The released model is evaluated across multilingual, English, code, and cross-lingual retrieval benchmarks.

## Problem

Can a compact text embedding system produce high-quality general-purpose sentence representations while remaining small enough for local or on-device use?

## The paper's method

EmbeddingGemma is a 308M-parameter text embedding model designed to provide strong general-purpose embeddings under a small memory and parameter budget.

## Key results of the paper

- STSBenchmark result reported in the paper: 88.16.
- MTEB multilingual mean task/type: 61.15 / 54.31 for the bf16 checkpoint.
- The paper reports strong aggregate quality even at 128 output dimensions.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-luna-xhigh` | +41.6 |
| `gpt-5.6-terra-xhigh` | +40.2 |
| `gpt-5.6-sol-xhigh` | +38.9 |
| `gpt-5.5-xhigh` | -1.4 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2509.20354 --mode innovate --agent claude-code
sw evaluate 2509.20354
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

