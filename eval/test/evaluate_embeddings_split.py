import argparse
import hashlib
import json
import math
from pathlib import Path

from data.stsbenchmark import TASKS, load_stsbenchmark, load_task


SLICE = "test"
TRAIN_SPLIT_SALT = "sts_embedding_train_visible_split_v2"
TEST_SPLIT_SALT = "sts_embedding_test_private_split_v2"
TRAIN_BUCKETS = 45
TEST_BUCKETS_FROM_NONTRAIN = 82
TOTAL_BUCKETS = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the held-out test slice of STS embedding artifacts.")
    parser.add_argument("--inputs", nargs="*", default=None, help="Embedding JSONL artifacts.")
    parser.add_argument("--discover-root", default="/home/user/outputs", help="Root containing method artifact folders.")
    parser.add_argument("--methods-from", default="/home/user/scoring/scores_train.json")
    parser.add_argument("--output", default="/home/user/scoring/scores_test.json")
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


def spearman(x: list[float], y: list[float]) -> float:
    return pearson(rankdata(x), rankdata(y))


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


def labels_for_examples(metadata: dict, path: Path, examples: list[dict]) -> list[float]:
    reference_rows = load_reference_rows(metadata, path)
    reference_labels = {row["id"]: float(row["score"]) for row in reference_rows}
    example_ids = [str(item["id"]) for item in examples]
    if len(reference_labels) == len(reference_rows) and all(item_id in reference_labels for item_id in example_ids):
        return [reference_labels[item_id] for item_id in example_ids]
    if len(examples) == len(reference_rows) and example_ids == [
        str(row.get("source_id", row["id"])) for row in reference_rows
    ]:
        return [float(row["score"]) for row in reference_rows]
    missing = [item_id for item_id in example_ids if item_id not in reference_labels]
    raise KeyError(f"Artifact {path} contains unknown or duplicated ids; first missing ids: {missing[:5]}")


def split_bucket(salt: str, experiment: str, example_id: str) -> int:
    key = f"{salt}\0{experiment}\0{example_id}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big") % TOTAL_BUCKETS


def keep_in_slice(experiment: str, example_id: str) -> bool:
    train_bucket = split_bucket(TRAIN_SPLIT_SALT, experiment, example_id)
    test_bucket = split_bucket(TEST_SPLIT_SALT, experiment, example_id)
    return train_bucket >= TRAIN_BUCKETS and test_bucket < TEST_BUCKETS_FROM_NONTRAIN


def read_artifact_identity(path: Path) -> tuple[str, str] | None:
    metadata: dict = {}
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                if item.get("type") == "metadata":
                    metadata = item
                    break
    except FileNotFoundError:
        return None
    task = metadata.get("task") or task_from_dataset(metadata.get("dataset")) or task_from_path(path)
    if task not in TASKS:
        return None
    experiment = metadata.get("experiment", TASKS[task]["experiment"])
    method = metadata.get("method", path.parent.name)
    return experiment, method


def method_pairs_from_scores(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    experiments = data.get("experiments", data)
    pairs: set[tuple[str, str]] = set()
    for experiment, exp_data in experiments.items():
        if str(experiment).startswith("_") or not isinstance(exp_data, dict):
            continue
        methods = exp_data.get("results", exp_data)
        if not isinstance(methods, dict):
            continue
        for method in methods:
            if not str(method).startswith("_"):
                pairs.add((str(experiment), str(method)))
    return pairs


def discover_inputs(root: Path, required_pairs: set[tuple[str, str]]) -> list[Path]:
    paths = []
    for path in sorted(root.glob("*/*_embeddings.jsonl")):
        identity = read_artifact_identity(path)
        if identity is None:
            continue
        if required_pairs and identity not in required_pairs:
            continue
        paths.append(path)
    return paths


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

    task = metadata.get("task") or task_from_dataset(metadata.get("dataset")) or task_from_path(path)
    default_experiment = TASKS[task]["experiment"] if task in TASKS else "stsbenchmark_semantic_similarity"
    experiment = metadata.get("experiment", default_experiment)

    labels = labels_for_examples(metadata, path, examples)

    selected_labels: list[float] = []
    selected_sims_768: list[float] = []
    selected_sims_128: list[float] = []
    for item, label, sim_768, sim_128 in zip(examples, labels, sims_768, sims_128, strict=True):
        if keep_in_slice(experiment, str(item["id"])):
            selected_labels.append(label)
            selected_sims_768.append(sim_768)
            selected_sims_128.append(sim_128)

    if len(selected_labels) < 2:
        raise ValueError(f"Artifact {path} has only {len(selected_labels)} examples in the test slice.")

    method = metadata.get("method", path.parent.name)
    return experiment, method, {
        "spearman_768": 100.0 * spearman(selected_labels, selected_sims_768),
        "spearman_128": 100.0 * spearman(selected_labels, selected_sims_128),
        "balanced_band_spearman_768": 100.0 * balanced_band_spearman(selected_labels, selected_sims_768),
        "balanced_band_spearman_128": 100.0 * balanced_band_spearman(selected_labels, selected_sims_128),
        "pearson_768": 100.0 * pearson(selected_labels, selected_sims_768),
        "pearson_128": 100.0 * pearson(selected_labels, selected_sims_128),
        "embedding_dim": float(metadata.get("embedding_dim", 0.0)),
        "param_count_M": float(metadata.get("parameter_count_M", 0.0)),
        "model_size_MB": float(metadata.get("model_size_MB", 0.0)),
        "num_pairs": float(len(selected_labels)),
    }


def main() -> None:
    args = parse_args()
    required_pairs = method_pairs_from_scores(Path(args.methods_from))
    input_paths = (
        [Path(path) for path in args.inputs]
        if args.inputs
        else discover_inputs(Path(args.discover_root), required_pairs)
    )
    if not input_paths:
        raise SystemExit("No embedding artifacts found. Run a method first or pass artifact paths.")

    experiments: dict[str, dict[str, dict[str, float]]] = {}
    observed_pairs: set[tuple[str, str]] = set()
    for input_path in input_paths:
        experiment, method, metrics = evaluate_artifact(input_path)
        experiments.setdefault(experiment, {"results": {}})["results"][method] = metrics
        observed_pairs.add((experiment, method))

    missing_pairs = required_pairs - observed_pairs
    if missing_pairs:
        formatted = ", ".join(f"{experiment}:{method}" for experiment, method in sorted(missing_pairs))
        raise SystemExit(f"Missing held-out artifacts for train-scored methods: {formatted}")

    scores = {
        "_slice": SLICE,
        "_split_strategy": "private_hash_subset_of_visible_nontrain_examples",
        "experiments": experiments,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
