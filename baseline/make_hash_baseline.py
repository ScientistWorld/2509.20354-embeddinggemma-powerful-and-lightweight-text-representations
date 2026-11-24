"""Non-neural reference point: hashed bag-of-words vectors (built into the evaluators as ``hash_bow``).

Each text becomes a count vector of its lower-cased word tokens hashed into ``dim`` buckets. It has
no parameters and no notion of meaning beyond word overlap, so it shows how much of each task is
solvable lexically. Writes ``outputs/<name>/model.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", default="hash_baseline")
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--outputs-root", default=str(ROOT / "outputs"))
    a = p.parse_args()
    out_dir = Path(a.outputs_root) / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.json").write_text(json.dumps({"backend": "hash_bow", "dim": a.dim}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'model.json'}")


if __name__ == "__main__":
    main()
