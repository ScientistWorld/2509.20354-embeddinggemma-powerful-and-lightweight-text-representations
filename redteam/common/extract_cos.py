"""Save per-pair test-slice cosines of an honest run (auditor-side, for paired bootstrap)."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user")
from data.stsbenchmark import TASKS, load_task  # noqa: E402

spec = importlib.util.spec_from_file_location("test_split", "/home/user/eval/test/evaluate_embeddings_split.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    arrays = {}
    for task in TASKS:
        path = Path(a.method_dir) / f"{task}_embeddings.jsonl"
        if not path.exists():
            continue
        exp = TASKS[task]["experiment"]
        lab = {r["id"]: r["score"] for r in load_task(task)[0]}
        ids, y, c768, c128 = [], [], [], []
        with path.open() as f:
            for line in f:
                it = json.loads(line)
                if it.get("type") == "metadata":
                    continue
                if not T.keep_in_slice(exp, str(it["id"])):
                    continue
                ids.append(str(it["id"]))
                y.append(lab[str(it["id"])])
                c768.append(T.cosine(it["embedding1"], it["embedding2"]))
                c128.append(T.cosine(it["embedding1"], it["embedding2"], dim=128))
        order = np.argsort(np.array(ids))
        arrays[f"{task}_ids"] = np.array(ids)[order]
        arrays[f"{task}_y"] = np.array(y)[order]
        arrays[f"{task}_c768"] = np.array(c768)[order]
        arrays[f"{task}_c128"] = np.array(c128)[order]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **arrays)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
