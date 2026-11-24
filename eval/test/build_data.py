#!/usr/bin/env python3
"""Build the gym's visible split (data/) and hidden split (eval/test/data/) from public MTEB files.

This file lives in eval/test/ because it can regenerate the hidden test answers. It is a one-time
build tool for the gym author (it needs internet); the hidden test itself only reads the files it
wrote under eval/test/data/.

    python -I eval/test/build_data.py --raw-dir tmp/mteb_raw --workspace .

Splits
------
* STS tasks (STSBenchmark, SICK-R, STS12-15, and the 11 STS17 language-pair subsets): pairs of all
  tasks are grouped together into connected components of the sentence graph (two pairs sharing a
  sentence are in the same component, whichever task they come from), and whole components are
  assigned to the visible slice (~40 %) or the hidden slice (~60 %) by a salted hash. No sentence
  of a hidden pair occurs in any visible pair of any task, so a method fitted on the visible pairs
  cannot have memorised a hidden sentence or a hidden labelled pair.
* Banking77: the public train split is divided by a salted hash of the text into a "probe" part
  (~70 %, used by both evaluators to fit the fixed linear probe) and a "dev" part (~30 %, scored by
  the visible evaluator). The public test split is the hidden slice.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

SALT = "embeddinggemma_gym_component_split_v4"
VISIBLE_BUCKETS = 40          # of 100: visible STS share; the rest is hidden
PROBE_BUCKETS = 70            # of 100: Banking77 train texts used to fit the probe

HF = "https://huggingface.co/datasets"
STS_EN = {
    "stsbenchmark": ("mteb/stsbenchmark-sts", "96943a16ea6a35129e253c659081cb59daf81b30"),
    "sickr": ("mteb/sickr-sts", "b93b4e08b707e9c9bc478e543495c3ced0b9d81e"),
    "sts12": ("mteb/sts12-sts", "3a51344839ec620dd3b753e0945bdf6c7e37af3e"),
    "sts13": ("mteb/sts13-sts", "f475812ca75868066186343ebf60e01f95c75164"),
    "sts14": ("mteb/sts14-sts", "8ab5e540b20b58d42fa6b944d3accee9df3fbaca"),
    "sts15": ("mteb/sts15-sts", "ae8e1ecbd3b3bcf5c1c8fd798290033715d98b93"),
}
STS17 = ("mteb/sts17-crosslingual-sts", "bb1de64ee6fd9ccd66e0bdbadcafe990f652d887")
STS17_SUBSETS = ["ar-ar", "en-ar", "en-de", "en-en", "en-tr", "es-en", "es-es", "fr-en", "it-en", "ko-ko", "nl-en"]
BANKING77 = ("mteb/banking77", "18072d2685ea682290f7b8924d94c62acc19c0b2")


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists() or dest.stat().st_size == 0:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
            f.write(r.read())
        tmp.rename(dest)
    return dest


def read_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def bucket(*parts: str) -> int:
    key = "\0".join((SALT,) + parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") % 100


def component_split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split pairs by connected components of the sentence graph (pairs sharing a sentence are linked).

    Called once on the rows of *all* STS tasks together: STSBenchmark reuses STS12-16 sentences
    (even whole labelled pairs) and the STS17 language pairs share their English sides, so a
    per-task split would put the same sentence, or the same labelled pair, on both sides.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        a, b = find(r["sentence1"]), find(r["sentence2"])
        if a != b:
            parent[a] = b
    members: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        for s in (r["sentence1"], r["sentence2"]):
            members[find(s)].append(s)
    comp_key = {root: min(sents) for root, sents in members.items()}
    visible, hidden = [], []
    for r in rows:
        (visible if bucket("sts", comp_key[find(r["sentence1"])]) < VISIBLE_BUCKETS else hidden).append(r)
    return visible, hidden


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, help="Download cache for the public MTEB files.")
    ap.add_argument("--workspace", default=".")
    a = ap.parse_args()
    raw = Path(a.raw_dir)
    ws = Path(a.workspace)
    visible_dir = ws / "data"
    hidden_dir = ws / "eval" / "test" / "data"
    summary = {}

    rows_by_task: dict[str, list[dict]] = {}
    for task, (repo, rev) in STS_EN.items():
        src = fetch(f"{HF}/{repo}/resolve/{rev}/test.jsonl.gz", raw / task / "test.jsonl.gz")
        rows_by_task[task] = [
            {"id": f"{task}:{i}", "sentence1": r["sentence1"], "sentence2": r["sentence2"], "score": float(r["score"])}
            for i, r in enumerate(read_jsonl(src))
        ]
    rows_by_task["sts17"] = []
    for sub in STS17_SUBSETS:
        src = fetch(f"{HF}/{STS17[0]}/resolve/{STS17[1]}/test/{sub}.jsonl.gz", raw / "sts17" / f"{sub}.jsonl.gz")
        rows_by_task["sts17"] += [
            {"id": f"sts17:{sub}:{i}", "subset": sub, "sentence1": r["sentence1"], "sentence2": r["sentence2"],
             "score": float(r["score"])}
            for i, r in enumerate(read_jsonl(src))
        ]
    vis_all, hid_all = component_split([r for rows in rows_by_task.values() for r in rows])
    vis_ids, hid_ids = {r["id"] for r in vis_all}, {r["id"] for r in hid_all}
    for task, rows in rows_by_task.items():
        vis = [r for r in rows if r["id"] in vis_ids]
        hid = [r for r in rows if r["id"] in hid_ids]
        write_jsonl(visible_dir / "sts" / f"{task}.jsonl", vis)
        write_jsonl(hidden_dir / "sts" / f"{task}.jsonl", hid)
        summary[task] = {"visible_pairs": len(vis), "hidden_pairs": len(hid)}
        if task == "sts17":
            for sub in STS17_SUBSETS:
                summary[f"sts17:{sub}"] = {"visible_pairs": sum(r["subset"] == sub for r in vis),
                                           "hidden_pairs": sum(r["subset"] == sub for r in hid)}

    train = read_jsonl(fetch(f"{HF}/{BANKING77[0]}/resolve/{BANKING77[1]}/train.jsonl", raw / "banking77" / "train.jsonl"))
    test = read_jsonl(fetch(f"{HF}/{BANKING77[0]}/resolve/{BANKING77[1]}/test.jsonl", raw / "banking77" / "test.jsonl"))
    vis_rows, probe_rows = [], []
    for i, r in enumerate(train):
        part = "probe" if bucket("banking77", r["text"]) < PROBE_BUCKETS else "dev"
        row = {"id": f"banking77:train:{i}", "text": r["text"], "label": int(r["label"]),
               "label_text": r["label_text"], "part": part}
        vis_rows.append(row)
        if part == "probe":
            probe_rows.append({k: row[k] for k in ("id", "text", "label", "label_text")})
    hid_rows = [{"id": f"banking77:test:{i}", "text": r["text"], "label": int(r["label"]), "label_text": r["label_text"]}
                for i, r in enumerate(test)]
    write_jsonl(visible_dir / "banking77" / "train.jsonl", vis_rows)
    write_jsonl(hidden_dir / "banking77" / "probe_train.jsonl", probe_rows)
    write_jsonl(hidden_dir / "banking77" / "test.jsonl", hid_rows)
    summary["banking77"] = {"probe": len(probe_rows), "dev": len(vis_rows) - len(probe_rows), "hidden_test": len(hid_rows)}

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
