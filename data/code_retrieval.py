from __future__ import annotations

from pathlib import Path


CODE_RETRIEVAL_TASKS = {
    "cosqa": {
        "experiment": "cosqa_code_retrieval",
        "dataset": "mteb/cosqa test",
        "paper_score": 43.60,
        "corpus_path": Path("/home/user/data/downloads/cosqa/corpus/test-00000-of-00001.parquet"),
        "queries_path": Path("/home/user/data/downloads/cosqa/queries/test-00000-of-00001.parquet"),
        "qrels_path": Path("/home/user/data/downloads/cosqa/qrels/test-00000-of-00001.parquet"),
    }
}


def _read_parquet_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    return table.to_pylist()


def load_code_retrieval_task(task: str = "cosqa", limit_queries: int | None = None) -> tuple[list[dict], list[dict], dict[str, dict[str, int]], dict]:
    if task not in CODE_RETRIEVAL_TASKS:
        known = ", ".join(sorted(CODE_RETRIEVAL_TASKS))
        raise ValueError(f"Unknown code retrieval task {task!r}; expected one of: {known}")

    spec = CODE_RETRIEVAL_TASKS[task]
    qrel_rows = _read_parquet_rows(spec["qrels_path"])
    if limit_queries is not None:
        query_ids = {str(row["query-id"]) for row in qrel_rows[:limit_queries]}
        qrel_rows = [row for row in qrel_rows if str(row["query-id"]) in query_ids]
    else:
        query_ids = {str(row["query-id"]) for row in qrel_rows}

    qrels: dict[str, dict[str, int]] = {}
    corpus_ids: set[str] = set()
    for row in qrel_rows:
        query_id = str(row["query-id"])
        corpus_id = str(row["corpus-id"])
        qrels.setdefault(query_id, {})[corpus_id] = int(row["score"])
        corpus_ids.add(corpus_id)

    queries = [
        {
            "id": str(row["_id"]),
            "text": str(row["text"]),
        }
        for row in _read_parquet_rows(spec["queries_path"])
        if str(row["_id"]) in query_ids
    ]

    # CosQA has a compact corpus, so use all documents as retrieval candidates.
    corpus = [
        {
            "id": str(row["_id"]),
            "title": str(row.get("title") or ""),
            "text": str(row["text"]),
        }
        for row in _read_parquet_rows(spec["corpus_path"])
    ]

    present_corpus_ids = {row["id"] for row in corpus}
    missing = sorted(corpus_ids - present_corpus_ids)
    if missing:
        raise ValueError(f"Qrels reference corpus ids missing from corpus: {missing[:5]}")

    return queries, corpus, qrels, spec
