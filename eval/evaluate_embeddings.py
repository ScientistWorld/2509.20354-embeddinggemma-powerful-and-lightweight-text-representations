import argparse
import json
import math
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate STS embedding artifacts.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Embedding JSONL artifacts.")
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    return parser.parse_args()


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        avg_rank = (start + end - 1) / 2.0 + 1.0
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    rx = rankdata(np.asarray(x, dtype=np.float64))
    ry = rankdata(np.asarray(y, dtype=np.float64))
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / denom) if denom else 0.0


def cosine(a: list[float], b: list[float], dim: int | None = None) -> float:
    va = np.asarray(a[:dim], dtype=np.float32)
    vb = np.asarray(b[:dim], dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom else 0.0


def evaluate_artifact(path: Path) -> tuple[str, dict[str, float]]:
    metadata: dict = {}
    labels: list[float] = []
    sims_768: list[float] = []
    sims_128: list[float] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("type") == "metadata":
                metadata = item
                continue
            labels.append(float(item["score"]))
            sims_768.append(cosine(item["embedding1"], item["embedding2"]))
            sims_128.append(cosine(item["embedding1"], item["embedding2"], dim=128))

    method = metadata.get("method", path.parent.name)
    return method, {
        "spearman_768": 100.0 * spearman(labels, sims_768),
        "spearman_128": 100.0 * spearman(labels, sims_128),
        "embedding_dim": float(metadata.get("embedding_dim", 0.0)),
        "param_count_M": float(metadata.get("parameter_count_M", 0.0)),
        "model_size_MB": float(metadata.get("model_size_MB", 0.0)),
        "num_pairs": float(len(labels)),
    }


def main() -> None:
    args = parse_args()
    results: dict[str, dict[str, float]] = {}
    for input_path in args.inputs:
        method, metrics = evaluate_artifact(Path(input_path))
        results[method] = metrics

    scores = {
        "experiments": {
            "stsbenchmark_semantic_similarity": {
                "results": results,
            }
        }
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
