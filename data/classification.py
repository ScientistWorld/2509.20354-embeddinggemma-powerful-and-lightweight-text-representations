import json
from pathlib import Path


TASKS = {
    "banking77": {
        "train_path": Path("/home/user/data/downloads/banking77/train.jsonl"),
        "test_path": Path("/home/user/data/downloads/banking77/test.jsonl"),
        "dataset": "mteb/banking77 train/test",
        "experiment": "banking77_classification",
    },
}


def load_split(path: str | Path, split: str, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for index, line in enumerate(f):
            item = json.loads(line)
            rows.append(
                {
                    "id": f"{split}:{index}",
                    "split": split,
                    "text": item["text"],
                    "label": int(item["label"]),
                    "label_text": item.get("label_text", str(item["label"])),
                }
            )
            if limit is not None and len(rows) >= limit:
                break
    return rows


def load_task(task: str, limit: int | None = None) -> tuple[list[dict], list[dict], dict]:
    if task not in TASKS:
        known = ", ".join(sorted(TASKS))
        raise ValueError(f"Unknown classification task {task!r}; expected one of: {known}")
    spec = TASKS[task]
    train_rows = load_split(spec["train_path"], "train", limit=limit)
    test_rows = load_split(spec["test_path"], "test", limit=limit)
    return train_rows, test_rows, spec


def unique_texts(rows: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for row in rows:
        seen.setdefault(row["text"], None)
    return list(seen)
