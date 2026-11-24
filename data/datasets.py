"""Loaders for the visible (development) data of this gym.

Everything here is the *visible* slice. The hidden test slice is held by the evaluator only.

* ``data/sts/<task>.jsonl``: sentence pairs with a gold similarity ``score`` (0-5).
  Tasks: stsbenchmark, sickr, sts12, sts13, sts14, sts15 (English) and sts17 (11 language-pair
  subsets, field ``subset``). Pairs were split by connected components of the sentence graph, so
  no sentence of a hidden pair appears here.
* ``data/banking77/train.jsonl``: Banking77 training texts with intent ``label`` (77 classes).
  ``part == "probe"`` rows are the texts the evaluators use to fit their fixed linear probe;
  ``part == "dev"`` rows are scored by the visible evaluator.
"""

from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent

STS_TASKS = {
    "stsbenchmark": "stsbenchmark_semantic_similarity",
    "sickr": "sickr_semantic_relatedness",
    "sts12": "sts12_semantic_similarity",
    "sts13": "sts13_semantic_similarity",
    "sts14": "sts14_semantic_similarity",
    "sts15": "sts15_semantic_similarity",
    "sts17": "sts17_multilingual_similarity",
}
CLASSIFICATION_TASKS = {"banking77": "banking77_classification"}


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_sts(task: str) -> list[dict]:
    """Visible STS pairs: dicts with id, sentence1, sentence2, score (and subset for sts17)."""
    if task not in STS_TASKS:
        raise ValueError(f"unknown STS task {task!r}; expected one of {sorted(STS_TASKS)}")
    return _read_jsonl(DATA_DIR / "sts" / f"{task}.jsonl")


def load_banking77(part: str | None = None) -> list[dict]:
    """Visible Banking77 rows (id, text, label, label_text, part); filter by part='probe'|'dev'."""
    rows = _read_jsonl(DATA_DIR / "banking77" / "train.jsonl")
    return [r for r in rows if part is None or r["part"] == part]


def unique_sentences(rows: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for row in rows:
        seen.setdefault(row["sentence1"], None)
        seen.setdefault(row["sentence2"], None)
    return list(seen)
