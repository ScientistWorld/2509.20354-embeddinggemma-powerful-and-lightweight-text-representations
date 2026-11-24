#!/usr/bin/env python3
"""Child process of the visible-slice evaluator: embed text lists with one GGUF model via llama.cpp.

It is started by evaluate_train.py once per (model file, pooling, prompts) group, never sees any
label, and writes one float32 .npy per job. A crash here fails only the methods of this group.

    python embed_worker.py <config.json>

config = {"model": path, "pooling": "model"|"mean"|"cls"|"last", "n_ctx": int, "batch": int,
          "n_threads": int, "jobs": [{"name": str, "prompt": str, "texts_file": path, "out": path}]}
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    import llama_cpp
    from llama_cpp import Llama

    pooling = {
        "model": None,
        "mean": llama_cpp.LLAMA_POOLING_TYPE_MEAN,
        "cls": llama_cpp.LLAMA_POOLING_TYPE_CLS,
        "last": llama_cpp.LLAMA_POOLING_TYPE_LAST,
    }[cfg["pooling"]]
    n_ctx = int(cfg["n_ctx"])
    kwargs = {
        "model_path": cfg["model"],
        "embedding": True,
        "n_ctx": n_ctx,
        "n_batch": n_ctx,
        "n_ubatch": n_ctx,
        "n_threads": int(cfg["n_threads"]),
        "n_threads_batch": int(cfg["n_threads"]),
        "verbose": False,
    }
    if pooling is not None:
        kwargs["pooling_type"] = pooling
    llm = Llama(**kwargs)
    batch = int(cfg["batch"])

    for job in cfg["jobs"]:
        texts = json.loads(Path(job["texts_file"]).read_text(encoding="utf-8"))
        prompt = job["prompt"]
        rows: list[list[float]] = []
        dim = None
        for start in range(0, len(texts), batch):
            chunk = [prompt + t for t in texts[start : start + batch]]
            out = llm.embed(chunk, normalize=False, truncate=True)
            if not isinstance(out, list) or len(out) != len(chunk):
                raise SystemExit(f"model returned {type(out).__name__} of unexpected length for a batch of {len(chunk)}")
            for vec in out:
                if not isinstance(vec, list) or not vec or isinstance(vec[0], list):
                    raise SystemExit("model did not return one pooled vector per text (pooling 'none' is not allowed)")
                if dim is None:
                    dim = len(vec)
                if len(vec) != dim:
                    raise SystemExit("model returned vectors of inconsistent length")
                if not all(math.isfinite(x) for x in vec):
                    raise SystemExit("model returned a non-finite embedding value")
                rows.append(vec)
        arr = np.asarray(rows, dtype=np.float32).reshape(len(rows), dim or 0)
        out_path = Path(job["out"])
        tmp = out_path.with_name(out_path.name + ".part.npy")
        np.save(tmp, arr)
        tmp.rename(out_path)
        print(f"[embed_worker] {job['name']}: {arr.shape[0]} texts, dim {arr.shape[1]}", flush=True)


if __name__ == "__main__":
    main()
