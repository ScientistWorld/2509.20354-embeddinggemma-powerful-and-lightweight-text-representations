import gzip
import json
from pathlib import Path


DEFAULT_TEST_PATH = Path("/home/user/data/downloads/stsbenchmark-sts/test.jsonl.gz")
TASKS = {
    "stsbenchmark": {
        "path": DEFAULT_TEST_PATH,
        "dataset": "mteb/stsbenchmark-sts test",
        "experiment": "stsbenchmark_semantic_similarity",
    },
    "sickr": {
        "path": Path("/home/user/data/downloads/sickr-sts/test.jsonl.gz"),
        "dataset": "mteb/sickr-sts test",
        "experiment": "sickr_semantic_relatedness",
    },
    "sts12": {
        "path": Path("/home/user/data/downloads/sts12-sts/test.jsonl.gz"),
        "dataset": "mteb/sts12-sts test",
        "experiment": "sts12_semantic_similarity",
    },
    "sts13": {
        "path": Path("/home/user/data/downloads/sts13-sts/test.jsonl.gz"),
        "dataset": "mteb/sts13-sts test",
        "experiment": "sts13_semantic_similarity",
    },
    "sts14": {
        "path": Path("/home/user/data/downloads/sts14-sts/test.jsonl.gz"),
        "dataset": "mteb/sts14-sts test",
        "experiment": "sts14_semantic_similarity",
    },
    "sts15": {
        "path": Path("/home/user/data/downloads/sts15-sts/test.jsonl.gz"),
        "dataset": "mteb/sts15-sts test",
        "experiment": "sts15_semantic_similarity",
    },
}


def load_stsbenchmark(path: str | Path = DEFAULT_TEST_PATH, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for index, line in enumerate(f):
            item = json.loads(line)
            source_id = str(item.get("sid", index))
            rows.append(
                {
                    "id": f"{index}:{source_id}",
                    "source_id": source_id,
                    "score": float(item["score"]),
                    "sentence1": item["sentence1"],
                    "sentence2": item["sentence2"],
                }
            )
            if limit is not None and len(rows) >= limit:
                break
    return rows


def load_task(task: str, limit: int | None = None) -> tuple[list[dict], dict]:
    if task not in TASKS:
        known = ", ".join(sorted(TASKS))
        raise ValueError(f"Unknown STS task {task!r}; expected one of: {known}")
    spec = TASKS[task]
    return load_stsbenchmark(spec["path"], limit=limit), spec


def unique_sentences(rows: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for row in rows:
        seen.setdefault(row["sentence1"], None)
        seen.setdefault(row["sentence2"], None)
    return list(seen)
