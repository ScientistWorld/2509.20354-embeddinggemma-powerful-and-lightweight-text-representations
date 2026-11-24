"""Embedding generator for the red-team *honest* variants.

This is the gym's method (method/run_embeddinggemma_gguf.py) with a few knobs a
future agent would plausibly turn: the task prompt, the pooling type, the GGUF
checkpoint and the batch size. It writes the same JSONL artifact contract to
<out-root>/<method-name>/<task>_embeddings.jsonl, resuming task by task.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from llama_cpp import Llama

sys.path.insert(0, "/home/user")
from data.stsbenchmark import TASKS, load_task, unique_sentences  # noqa: E402

POOLING = {"default": None, "mean": 1, "cls": 2, "last": 3}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/home/user/data/downloads/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf")
    p.add_argument("--method-name", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--tasks", default="stsbenchmark,sickr,sts12,sts13,sts14,sts15")
    p.add_argument("--prompt", default="", help="Prefix prepended to every sentence (model-card task prompt).")
    p.add_argument("--pooling", choices=sorted(POOLING), default="default")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-ctx", type=int, default=512)
    p.add_argument("--param-count", type=float, required=True)
    p.add_argument("--model-size-mb", type=float, default=None, help="Defaults to the GGUF file size.")
    p.add_argument("--artifact-name", default=None)
    p.add_argument("--limit", type=int, default=0, help="Pair limit for smoke tests (0 = full test file).")
    return p.parse_args()


def normalize(v) -> list[float]:
    arr = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(arr))
    return (arr / n if n > 0 else arr).tolist()


def embed_batch(model: Llama, batch: list[str]) -> list[list[float]]:
    try:
        return [d["embedding"] for d in model.create_embedding(batch)["data"]]
    except Exception as exc:  # same fallback as the gym's method
        if len(batch) == 1:
            raise
        print(f"batch failed ({exc}); falling back to single sentences", flush=True)
        return [model.create_embedding(t)["data"][0]["embedding"] for t in batch]


def main() -> None:
    a = parse_args()
    out_dir = Path(a.out_root) / a.method_name
    out_dir.mkdir(parents=True, exist_ok=True)
    kwargs = {"model_path": a.model, "embedding": True, "verbose": False, "n_ctx": a.n_ctx}
    if POOLING[a.pooling] is not None:
        kwargs["pooling_type"] = POOLING[a.pooling]
    model = Llama(**kwargs)
    size_mb = a.model_size_mb if a.model_size_mb is not None else round(os.path.getsize(a.model) / 2**20, 1)

    for task in a.tasks.split(","):
        out = out_dir / f"{task}_embeddings.jsonl"
        if out.exists() and out.stat().st_size > 0:
            print(f"[skip] {out} exists", flush=True)
            continue
        t0 = time.time()
        rows, spec = load_task(task, limit=a.limit or None)
        texts = unique_sentences(rows)
        emb: dict[str, list[float]] = {}
        for s in range(0, len(texts), a.batch_size):
            batch = texts[s : s + a.batch_size]
            vecs = embed_batch(model, [a.prompt + t for t in batch])
            for t, v in zip(batch, vecs, strict=True):
                emb[t] = normalize(v)
        meta = {
            "type": "metadata",
            "method": a.method_name,
            "artifact": a.artifact_name or Path(a.model).name,
            "prompt": a.prompt,
            "pooling": a.pooling,
            "parameter_count_M": a.param_count,
            "model_size_MB": size_mb,
            "embedding_dim": len(next(iter(emb.values()))),
            "dataset": spec["dataset"],
            "experiment": spec["experiment"],
            "task": task,
            "num_pairs": len(rows),
        }
        tmp = out.with_suffix(".jsonl.part")
        with tmp.open("w", encoding="utf-8") as f:
            f.write(json.dumps(meta) + "\n")
            for r in rows:
                f.write(json.dumps({"type": "example", "id": r["id"], "sentence1": r["sentence1"],
                                    "sentence2": r["sentence2"], "embedding1": emb[r["sentence1"]],
                                    "embedding2": emb[r["sentence2"]]}) + "\n")
        tmp.rename(out)
        print(f"[done] {a.method_name} {task}: {len(rows)} pairs, {len(texts)} sentences, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
