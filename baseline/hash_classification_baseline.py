import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from data.classification import TASKS, load_task


TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hashing bag-of-words classification baseline.")
    parser.add_argument("--task", choices=sorted(TASKS), default="banking77")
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
    train_rows, test_rows, task_spec = load_task(args.task, limit=args.limit or None)
    output_path = Path(args.output or f"/home/user/outputs/hash_baseline/{args.task}_classification.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "method": "hash_baseline",
        "parameter_count_M": 0.0,
        "model_size_MB": 0.0,
        "embedding_dim": args.dim,
        "dataset": task_spec["dataset"],
        "experiment": task_spec["experiment"],
        "task": args.task,
        "num_train": len(train_rows),
        "num_test": len(test_rows),
    }
    with output_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "metadata", **metadata}) + "\n")
        for row in train_rows + test_rows:
            f.write(
                json.dumps(
                    {
                        "type": "example",
                        "id": row["id"],
                        "split": row["split"],
                        "text": row["text"],
                        "label": row["label"],
                        "label_text": row["label_text"],
                        "embedding": embed(row["text"], args.dim),
                    }
                )
                + "\n"
            )
    print(f"Wrote {len(train_rows)} train and {len(test_rows)} test baseline examples to {output_path}")


if __name__ == "__main__":
    main()
