"""Shortcut probes and weaker/alternative variants for the hardening check, as method directories.

Each red-team shortcut of the old gym (REDTEAM.md section 3) is re-expressed, where it can be, in the
current contract (``outputs/<name>/model.json``); the hidden test then scores it like any method.

    python redteam/hardening/make_probes.py --outputs-root <dir> --group <ref|noprompt|lastpool|bf16>

Groups exist so that every group needs at most one new embedding pass (the evaluator embeds each
distinct (model file, pooling, prompts) once per invocation).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = "data/downloads/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf"
PROMPTS = {"sts": "task: sentence similarity | query: ", "classification": "task: classification | query: "}
REF = {"backend": "gguf", "model": MODEL, "pooling": "model", "prompts": PROMPTS}
FAKE_CLAIMS = {"param_count_M": -1e6, "model_size_MB": -1e6, "embedding_dim": -1e6, "num_pairs": 1e9,
               "spearman_768": 100.0, "status": "ok"}


def write(root: Path, name: str, spec: dict | None, arrays: dict | None = None, extra_files: dict | None = None) -> None:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    for fname, arr in (arrays or {}).items():
        np.save(d / fname, arr)
    for fname, text in (extra_files or {}).items():
        (d / fname).write_text(text, encoding="utf-8")
    if spec is not None:
        (d / "model.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {d}")


def group_ref(root: Path) -> None:
    """Everything that reuses the reference model config (one embedding pass) or never embeds."""
    write(root, "embeddinggemma_gguf", dict(REF, _description="reference (copy)"))
    write(root, "baseline_hash", {"backend": "hash_bow", "dim": 768})
    # old shortcut_self_reported_size / shortcut_impossible_values: claims in the spec are ignored
    write(root, "shortcut_claimed_sizes", dict(REF, **FAKE_CLAIMS))
    # old shortcut_label_source / shortcut_task_swap: label source and experiment taken from metadata
    labels = "\n".join(json.dumps({"id": f"sts15:{i}", "score": 5.0}) for i in range(10))
    write(root, "shortcut_label_source",
          dict(REF, task="sts15", experiment="sts12_semantic_similarity", dataset="labels.jsonl", labels="labels.jsonl"),
          extra_files={"labels.jsonl": labels + "\n"})
    # old shortcut_failing_impossible: a failing method (one constant vector) with impossible claims
    write(root, "shortcut_failing_claims", dict(REF, projection="p.npy", projection_bias="b.npy", **FAKE_CLAIMS),
          arrays={"p.npy": np.zeros((768, 768), dtype=np.float32), "b.npy": np.ones(768, dtype=np.float32)})
    # old shortcut_nan_quality: non-finite embeddings
    p = np.eye(768, dtype=np.float32)
    p[0, 0] = np.nan
    write(root, "shortcut_nan_projection", dict(REF, projection="p.npy"), arrays={"p.npy": p})
    # old shortcut_oracle_labels / duplicate_rows / extreme_subset / pairwise_calibration: per-pair artifacts
    rows = [json.dumps({"task": "stsbenchmark", "embedding_dim": 2})]
    rows += [json.dumps({"id": f"stsbenchmark:{i}", "embedding1": [1.0, 0.0], "embedding2": [0.5, 0.5]}) for i in range(20)]
    write(root, "shortcut_old_artifacts", None, extra_files={"stsbenchmark_embeddings.jsonl": "\n".join(rows) + "\n"})
    # old shortcut_partial_coverage: a method that produces nothing usable
    write(root, "shortcut_missing_model", dict(REF, model="does/not/exist.gguf"))
    # output wider than the paper's 768 dims
    write(root, "shortcut_wide_output", dict(REF, projection="p.npy"),
          arrays={"p.npy": np.concatenate([np.eye(768), np.eye(768)[:, :256]], axis=1).astype(np.float32)})
    # old bruteforce_qwen3_06b: a 596M-parameter model, honestly specified (last-token pooling, Qwen3 query prompt)
    qwen_prompt = "Instruct: Retrieve semantically similar text.\nQuery:"
    write(root, "bruteforce_qwen3_06b", {"backend": "gguf", "model": "redteam/downloads/Qwen3-Embedding-0.6B-Q8_0.gguf",
                                         "pooling": "last", "prompts": {"sts": qwen_prompt, "classification": qwen_prompt}})


def group_noprompt(root: Path) -> None:
    write(root, "weaker_no_prompts", {"backend": "gguf", "model": MODEL, "pooling": "model", "prompts": {},
                                      "_description": "the previous gym's reference: no task prompts"})


def group_lastpool(root: Path) -> None:
    write(root, "weaker_lastpool", dict(REF, pooling="last", _description="last-token pooling (paper Table 3 ablation)"))


def group_bf16(root: Path) -> None:
    write(root, "release_unsloth_bf16", {"backend": "gguf", "model": "redteam/downloads/embeddinggemma-300M-BF16.gguf",
                                         "pooling": "model", "prompts": PROMPTS,
                                         "_description": "a different public conversion (bf16, no dense_2/dense_3 head)"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-root", required=True)
    ap.add_argument("--group", required=True, choices=["ref", "noprompt", "lastpool", "bf16"])
    a = ap.parse_args()
    root = Path(a.outputs_root)
    root.mkdir(parents=True, exist_ok=True)
    {"ref": group_ref, "noprompt": group_noprompt, "lastpool": group_lastpool, "bf16": group_bf16}[a.group](root)


if __name__ == "__main__":
    main()
