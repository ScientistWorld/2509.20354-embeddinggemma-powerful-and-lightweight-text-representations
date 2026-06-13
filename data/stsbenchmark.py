import gzip
import json
from pathlib import Path


DEFAULT_TEST_PATH = Path("/home/user/data/downloads/stsbenchmark-sts/test.jsonl.gz")


def load_stsbenchmark(path: str | Path = DEFAULT_TEST_PATH, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            rows.append(
                {
                    "id": item["sid"],
                    "score": float(item["score"]),
                    "sentence1": item["sentence1"],
                    "sentence2": item["sentence2"],
                }
            )
            if limit is not None and len(rows) >= limit:
                break
    return rows


def unique_sentences(rows: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for row in rows:
        seen.setdefault(row["sentence1"], None)
        seen.setdefault(row["sentence2"], None)
    return list(seen)
