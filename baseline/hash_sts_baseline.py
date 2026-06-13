import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from data.stsbenchmark import DEFAULT_TEST_PATH, TASKS, load_stsbenchmark, load_task


TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hashing bag-of-words STS baseline.")
    parser.add_argument("--task", choices=sorted(TASKS), default="stsbenchmark")
    parser.add_argument("--data", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dim", type=int, default=768)
    return parser.parse_args()


def stable_bucket(token: str, dim: int) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "little") % dim


def embed(text: str, dim: int) -> list[float]:
    vec = np.zeros(dim, dtype=np.float32)
    for token in TOKEN_RE.findall(text.lower()):
        vec[stable_bucket(token, dim)] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()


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
    output_path = Path(args.output or f"/home/user/outputs/hash_baseline/{args.task}_embeddings.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "method": "hash_baseline",
        "parameter_count_M": 0.0,
        "model_size_MB": 0.0,
        "embedding_dim": args.dim,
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
                        "embedding1": embed(row["sentence1"], args.dim),
                        "embedding2": embed(row["sentence2"], args.dim),
                    }
                )
                + "\n"
            )
    print(f"Wrote {len(rows)} baseline STS pairs to {output_path}")


if __name__ == "__main__":
    main()
