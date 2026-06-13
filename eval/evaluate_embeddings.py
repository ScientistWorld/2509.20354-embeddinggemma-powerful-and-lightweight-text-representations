import argparse
import json
import math
from pathlib import Path

from data.stsbenchmark import TASKS, load_stsbenchmark, load_task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate STS embedding artifacts.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Embedding JSONL artifacts.")
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    return parser.parse_args()


def rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda idx: values[idx])
    ranks = [0.0] * len(values)
    sorted_values = [values[idx] for idx in order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        avg_rank = (start + end - 1) / 2.0 + 1.0
        for idx in order[start:end]:
            ranks[idx] = avg_rank
        start = end
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    return pearson(rankdata(x), rankdata(y))


def pearson(x: list[float], y: list[float]) -> float:
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    centered_x = [value - mean_x for value in x]
    centered_y = [value - mean_y for value in y]
    dot_xy = sum(a * b for a, b in zip(centered_x, centered_y, strict=True))
    dot_xx = sum(a * a for a in centered_x)
    dot_yy = sum(b * b for b in centered_y)
    denom = math.sqrt(dot_xx * dot_yy)
    return dot_xy / denom if denom else 0.0


def median(values: list[float]) -> float:
    sorted_values = sorted(values)
    midpoint = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return sorted_values[midpoint]
    return (sorted_values[midpoint - 1] + sorted_values[midpoint]) / 2.0


def balanced_band_spearman(labels: list[float], sims: list[float]) -> float:
    threshold = median(labels)
    low = [(label, sim) for label, sim in zip(labels, sims, strict=True) if label <= threshold]
    high = [(label, sim) for label, sim in zip(labels, sims, strict=True) if label > threshold]
    if len(low) < 2 or len(high) < 2:
        return spearman(labels, sims)
    low_labels, low_sims = zip(*low, strict=True)
    high_labels, high_sims = zip(*high, strict=True)
    return (spearman(list(low_labels), list(low_sims)) + spearman(list(high_labels), list(high_sims))) / 2.0


def cosine(a: list[float], b: list[float], dim: int | None = None) -> float:
    va = a[:dim]
    vb = b[:dim]
    dot = sum(x * y for x, y in zip(va, vb, strict=True))
    norm_a = math.sqrt(sum(x * x for x in va))
    norm_b = math.sqrt(sum(y * y for y in vb))
    denom = norm_a * norm_b
    return dot / denom if denom else 0.0


def task_from_path(path: Path) -> str | None:
    name = path.stem
    if name.endswith("_embeddings"):
        name = name[: -len("_embeddings")]
    return name if name in TASKS else None


def task_from_dataset(dataset: str | None) -> str | None:
    if not dataset:
        return None
    for task, spec in TASKS.items():
        if dataset == spec["dataset"] or dataset.startswith(spec["dataset"].split()[0]):
            return task
    return None


def load_reference_rows(metadata: dict, path: Path) -> list[dict]:
    task = metadata.get("task") or task_from_dataset(metadata.get("dataset")) or task_from_path(path)
    dataset = metadata.get("dataset")
    if task in TASKS:
        rows, _ = load_task(task)
    elif dataset:
        rows = load_stsbenchmark(dataset)
    else:
        raise ValueError("Artifact examples do not include scores and metadata has no task or dataset label source.")
    return rows


def evaluate_artifact(path: Path) -> tuple[str, str, dict[str, float]]:
    metadata: dict = {}
    examples: list[dict] = []
    sims_768: list[float] = []
    sims_128: list[float] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("type") == "metadata":
                metadata = item
                continue
            examples.append(item)
            sims_768.append(cosine(item["embedding1"], item["embedding2"]))
            sims_128.append(cosine(item["embedding1"], item["embedding2"], dim=128))

    if all("score" in item for item in examples):
        labels = [float(item["score"]) for item in examples]
    else:
        reference_rows = load_reference_rows(metadata, path)
        reference_labels = {row["id"]: float(row["score"]) for row in reference_rows}
        example_ids = [str(item["id"]) for item in examples]
        if len(reference_labels) == len(reference_rows) and all(item_id in reference_labels for item_id in example_ids):
            labels = [reference_labels[item_id] for item_id in example_ids]
        elif len(examples) == len(reference_rows) and example_ids == [
            str(row.get("source_id", row["id"])) for row in reference_rows
        ]:
            labels = [float(row["score"]) for row in reference_rows]
        else:
            missing = [item_id for item_id in example_ids if item_id not in reference_labels]
            raise KeyError(f"Artifact {path} contains unknown or duplicated ids; first missing ids: {missing[:5]}")

    method = metadata.get("method", path.parent.name)
    task = metadata.get("task") or task_from_dataset(metadata.get("dataset")) or task_from_path(path)
    default_experiment = TASKS[task]["experiment"] if task in TASKS else "stsbenchmark_semantic_similarity"
    experiment = metadata.get("experiment", default_experiment)
    return experiment, method, {
        "spearman_768": 100.0 * spearman(labels, sims_768),
        "spearman_128": 100.0 * spearman(labels, sims_128),
        "balanced_band_spearman_768": 100.0 * balanced_band_spearman(labels, sims_768),
        "balanced_band_spearman_128": 100.0 * balanced_band_spearman(labels, sims_128),
        "pearson_768": 100.0 * pearson(labels, sims_768),
        "pearson_128": 100.0 * pearson(labels, sims_128),
        "embedding_dim": float(metadata.get("embedding_dim", 0.0)),
        "param_count_M": float(metadata.get("parameter_count_M", 0.0)),
        "model_size_MB": float(metadata.get("model_size_MB", 0.0)),
        "num_pairs": float(len(labels)),
    }


def main() -> None:
    args = parse_args()
    experiments: dict[str, dict[str, dict[str, float]]] = {}
    for input_path in args.inputs:
        experiment, method, metrics = evaluate_artifact(Path(input_path))
        experiments.setdefault(experiment, {"results": {}})["results"][method] = metrics

    scores = {"experiments": experiments}
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
