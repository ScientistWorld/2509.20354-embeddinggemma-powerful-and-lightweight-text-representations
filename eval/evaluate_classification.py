import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate classification embedding artifacts.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Classification embedding JSONL artifacts.")
    parser.add_argument("--output", default="/home/user/scoring/classification_scores.json")
    return parser.parse_args()


def fit_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray) -> np.ndarray:
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42,
            solver="lbfgs",
            multi_class="auto",
        ),
    )
    clf.fit(train_x, train_y)
    return clf.predict(test_x)


def evaluate_artifact(path: Path) -> tuple[str, str, dict[str, float]]:
    metadata: dict = {}
    train_embeddings: list[list[float]] = []
    train_labels: list[int] = []
    test_embeddings: list[list[float]] = []
    test_labels: list[int] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("type") == "metadata":
                metadata = item
                continue
            if item["split"] == "train":
                train_embeddings.append(item["embedding"])
                train_labels.append(int(item["label"]))
            elif item["split"] == "test":
                test_embeddings.append(item["embedding"])
                test_labels.append(int(item["label"]))
            else:
                raise ValueError(f"Unknown split {item['split']!r} in {path}")

    train_x = np.asarray(train_embeddings, dtype=np.float32)
    test_x = np.asarray(test_embeddings, dtype=np.float32)
    train_y = np.asarray(train_labels, dtype=np.int64)
    test_y = np.asarray(test_labels, dtype=np.int64)

    pred_768 = fit_predict(train_x, train_y, test_x)
    pred_128 = fit_predict(train_x[:, :128], train_y, test_x[:, :128])
    method = metadata.get("method", path.parent.name)
    experiment = metadata.get("experiment", "banking77_classification")
    return experiment, method, {
        "accuracy_768": 100.0 * float(accuracy_score(test_y, pred_768)),
        "accuracy_128": 100.0 * float(accuracy_score(test_y, pred_128)),
        "embedding_dim": float(metadata.get("embedding_dim", 0.0)),
        "param_count_M": float(metadata.get("parameter_count_M", 0.0)),
        "model_size_MB": float(metadata.get("model_size_MB", 0.0)),
        "num_train": float(len(train_y)),
        "num_test": float(len(test_y)),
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
