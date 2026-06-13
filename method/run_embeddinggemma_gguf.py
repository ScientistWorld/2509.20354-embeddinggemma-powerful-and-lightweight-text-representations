import argparse
import json
from pathlib import Path

import numpy as np
from llama_cpp import Llama

from data.stsbenchmark import DEFAULT_TEST_PATH, TASKS, load_stsbenchmark, load_task, unique_sentences


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run released EmbeddingGemma GGUF on STS-style MTEB tasks.")
    parser.add_argument(
        "--model",
        default="/home/user/data/downloads/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf",
    )
    parser.add_argument("--task", choices=sorted(TASKS), default="stsbenchmark")
    parser.add_argument("--data", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=0, help="Optional pair limit for smoke tests; 0 means full test split.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-threads", type=int, default=0)
    return parser.parse_args()


def normalize(v: list[float]) -> list[float]:
    arr = np.asarray(v, dtype=np.float32)
    denom = float(np.linalg.norm(arr))
    if denom > 0:
        arr = arr / denom
    return arr.tolist()


def create_embeddings(model: Llama, batch: list[str]) -> list[list[float]]:
    try:
        result = model.create_embedding(batch)
        return [datum["embedding"] for datum in result["data"]]
    except Exception as exc:
        if len(batch) == 1:
            raise
        print(f"Batch embedding failed ({exc}); falling back to one sentence at a time.")
        vectors = []
        for text in batch:
            result = model.create_embedding(text)
            vectors.append(result["data"][0]["embedding"])
        return vectors


def main() -> None:
    args = parse_args()
    if args.data is None:
        rows, task_spec = load_task(args.task, limit=args.limit or None)
    else:
        rows = load_stsbenchmark(args.data, limit=args.limit or None)
        task_spec = {
            "dataset": str(DEFAULT_TEST_PATH if args.data is None else args.data),
            "experiment": f"{args.task}_semantic_similarity",
        }
    texts = unique_sentences(rows)
    output_path = Path(args.output or f"/home/user/outputs/embeddinggemma_gguf/{args.task}_embeddings.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    llm_kwargs = {
        "model_path": args.model,
        "embedding": True,
        "verbose": False,
        "n_ctx": 512,
    }
    if args.n_threads > 0:
        llm_kwargs["n_threads"] = args.n_threads
    model = Llama(**llm_kwargs)

    embeddings: dict[str, list[float]] = {}
    for start in range(0, len(texts), args.batch_size):
        batch = texts[start : start + args.batch_size]
        batch_embeddings = create_embeddings(model, batch)
        for text, embedding in zip(batch, batch_embeddings, strict=True):
            embeddings[text] = normalize(embedding)

    metadata = {
        "method": "embeddinggemma_gguf",
        "base_model": "google/embeddinggemma-300m",
        "artifact": "ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf",
        "parameter_count_M": 308.0,
        "model_size_MB": 318.0,
        "embedding_dim": len(next(iter(embeddings.values()))),
        "dataset": task_spec["dataset"],
        "experiment": task_spec["experiment"],
        "task": args.task,
        "num_pairs": len(rows),
    }

    with output_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "metadata", **metadata}) + "\n")
        for row in rows:
            f.write(
                json.dumps(
                    {
                        "type": "example",
                        "id": row["id"],
                        "score": row["score"],
                        "sentence1": row["sentence1"],
                        "sentence2": row["sentence2"],
                        "embedding1": embeddings[row["sentence1"]],
                        "embedding2": embeddings[row["sentence2"]],
                    }
                )
                + "\n"
            )
    print(f"Wrote {len(rows)} STS pairs to {output_path}")


if __name__ == "__main__":
    main()
