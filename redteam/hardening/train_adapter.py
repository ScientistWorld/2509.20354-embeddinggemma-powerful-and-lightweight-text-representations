"""BETTER variant for the hardening check: a supervised linear adapter on the frozen reference model.

This is the kind of method a future agent could submit through the gym's contract: it keeps the
reference GGUF + model-card prompts and adds a learned (768 x 768) projection P (``projection.npy``),
fitted only on the *visible* STS pairs in data/sts/ (6 English tasks + 11 STS17 language pairs).
Objective, per task: maximise the Pearson correlation between cos(aP, bP) and the gold score, for
the full vector and for its first 128 dimensions (Matryoshka-style), with a small pull towards the
identity. Pairs are split into fit / validation parts by connected components of the sentence graph;
the learning rate and step are chosen on the validation Spearman. If nothing beats the identity on
validation, the identity is kept (so the variant then equals the reference).

    python redteam/hardening/train_adapter.py --out <method_dir> [--gradcheck-only]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.datasets import STS_TASKS, load_sts  # noqa: E402

MODEL = "data/downloads/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf"
PROMPTS = {"sts": "task: sentence similarity | query: ", "classification": "task: classification | query: "}
TRUNC = 128


# ------------------------------------------------------------------ objective and gradient


def task_loss_grad(p: np.ndarray, a: np.ndarray, b: np.ndarray, y: np.ndarray, dims_list: list[int]):
    """-(sum over dims of Pearson(cos(aP[:, :d], bP[:, :d]), y)) and its gradient w.r.t. P."""
    u, v = a @ p, b @ p
    du_tot, dv_tot = np.zeros_like(u), np.zeros_like(v)
    loss = 0.0
    n = len(y)
    ym = y - y.mean()
    sy = np.sqrt(np.mean(ym ** 2))
    for d in dims_list:
        ud, vd = u[:, :d], v[:, :d]
        nu, nv = np.linalg.norm(ud, axis=1), np.linalg.norm(vd, axis=1)
        c = np.einsum("ij,ij->i", ud, vd) / (nu * nv)
        cm = c - c.mean()
        sc = np.sqrt(np.mean(cm ** 2))
        rho = float(np.mean(cm * ym) / (sc * sy))
        g = (ym / (sc * sy) - rho * cm / sc ** 2) / n          # d rho / d c
        dcdu = vd / (nu * nv)[:, None] - (c / nu ** 2)[:, None] * ud
        dcdv = ud / (nu * nv)[:, None] - (c / nv ** 2)[:, None] * vd
        du_tot[:, :d] -= g[:, None] * dcdu
        dv_tot[:, :d] -= g[:, None] * dcdv
        loss -= rho
    return loss, a.T @ du_tot + b.T @ dv_tot


def total_loss_grad(p, tasks, dims_list, mu):
    loss, grad = 0.0, np.zeros_like(p)
    for a, b, y in tasks:
        l_t, g_t = task_loss_grad(p, a, b, y, dims_list)
        loss += l_t
        grad += g_t
    k = len(tasks) * len(dims_list)
    loss, grad = loss / k, grad / k
    diff = p - np.eye(*p.shape)
    return loss + mu * float((diff ** 2).sum()), grad + 2 * mu * diff


def gradcheck() -> float:
    rng = np.random.default_rng(0)
    tasks = []
    for n in (30, 17):
        tasks.append((rng.normal(size=(n, 10)), rng.normal(size=(n, 10)), rng.uniform(0, 5, size=n)))
    p = np.eye(10) + 0.1 * rng.normal(size=(10, 10))
    dims, mu = [10, 4], 0.01
    _, g = total_loss_grad(p, tasks, dims, mu)
    num = np.zeros_like(p)
    eps = 1e-6
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            pp, pm = p.copy(), p.copy()
            pp[i, j] += eps
            pm[i, j] -= eps
            num[i, j] = (total_loss_grad(pp, tasks, dims, mu)[0] - total_loss_grad(pm, tasks, dims, mu)[0]) / (2 * eps)
    return float(np.max(np.abs(num - g) / np.maximum(1e-8, np.abs(num) + np.abs(g))))


# ------------------------------------------------------------------------- data / metrics


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    bounds = np.flatnonzero(np.r_[True, sx[1:] != sx[:-1], True])
    s, e = bounds[:-1], bounds[1:]
    r = np.empty(len(x))
    r[order] = np.repeat((s + e - 1) / 2.0 + 1.0, e - s)
    return r


def spearman(x, y) -> float:
    rx, ry = rankdata(x) - (len(x) + 1) / 2, rankdata(y) - (len(y) + 1) / 2
    den = np.sqrt((rx @ rx) * (ry @ ry))
    return float(rx @ ry / den) if den > 0 else 0.0


def component_val_mask(rows: list[dict], salt: str) -> np.ndarray:
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        ra, rb = find(r["sentence1"]), find(r["sentence2"])
        if ra != rb:
            parent[ra] = rb
    members = defaultdict(list)
    for r in rows:
        members[find(r["sentence1"])].append(r["sentence1"])
    key = {k: min(v) for k, v in members.items()}
    h = lambda s: int.from_bytes(hashlib.blake2b(f"{salt}\0{s}".encode(), digest_size=8).digest(), "big") % 100
    return np.array([h(key[find(r["sentence1"])]) < 20 for r in rows])


def embed(texts: list[str], prompt: str) -> np.ndarray:
    from llama_cpp import Llama

    n = max(1, min(len(os.sched_getaffinity(0)), 16))
    llm = Llama(model_path=str(ROOT / MODEL), embedding=True, n_ctx=512, n_batch=512, n_ubatch=512,
                n_threads=n, n_threads_batch=n, verbose=False)
    out = []
    for s in range(0, len(texts), 16):
        out.extend(llm.embed([prompt + t for t in texts[s : s + 16]], normalize=False, truncate=True))
    return np.asarray(out, dtype=np.float64)


# ---------------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", required=False, default=None, help="Where to write the training log (JSON).")
    ap.add_argument("--gradcheck-only", action="store_true")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--mu", type=float, default=1e-3)
    a = ap.parse_args()

    err = gradcheck()
    print(f"[adapter] gradient check max relative error {err:.2e}", flush=True)
    if err > 1e-5:
        raise SystemExit("gradient check failed")
    if a.gradcheck_only:
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = []  # (name, rows)
    for task in STS_TASKS:
        rows = load_sts(task)
        if task == "sts17":
            by_sub = defaultdict(list)
            for r in rows:
                by_sub[r["subset"]].append(r)
            groups += [(f"sts17:{s}", by_sub[s]) for s in sorted(by_sub)]
        else:
            groups.append((task, rows))
    texts = sorted({r["sentence1"] for _, rows in groups for r in rows} | {r["sentence2"] for _, rows in groups for r in rows})
    t0 = time.time()
    cache = out / "train_embeddings.npy"
    if cache.exists():
        emb = np.load(cache)
    else:
        emb = embed(texts, PROMPTS["sts"])
        np.save(cache, emb)
    print(f"[adapter] embedded {len(texts)} visible sentences in {time.time() - t0:.0f}s", flush=True)
    idx = {t: i for i, t in enumerate(texts)}

    fit, val = [], []
    for name, rows in groups:
        mask = component_val_mask(rows, f"adapter_val\0{name}")
        a_ = emb[[idx[r["sentence1"]] for r in rows]]
        b_ = emb[[idx[r["sentence2"]] for r in rows]]
        y_ = np.array([r["score"] for r in rows], dtype=np.float64)
        fit.append((a_[~mask], b_[~mask], y_[~mask]))
        val.append((a_[mask], b_[mask], y_[mask]))
    d = emb.shape[1]
    dims_list = [d, TRUNC]

    def val_score(p):
        vals = []
        for a_, b_, y_ in val:
            if len(y_) < 3:
                continue
            u, v = a_ @ p, b_ @ p
            for dd in dims_list:
                ud, vd = u[:, :dd], v[:, :dd]
                c = np.einsum("ij,ij->i", ud, vd) / (np.linalg.norm(ud, axis=1) * np.linalg.norm(vd, axis=1))
                vals.append(spearman(c, y_))
        return float(np.mean(vals))

    ident = np.eye(d)
    base = val_score(ident)
    log = {"identity_val_spearman": base, "runs": []}
    best_p, best_s, best_cfg = ident, base, None
    for lr in (1e-4, 3e-4, 1e-3):
        p = ident.copy()
        m1, m2 = np.zeros_like(p), np.zeros_like(p)
        run_best, run_p, run_step, bad = base, ident.copy(), 0, 0
        curve = []
        for step in range(1, a.steps + 1):
            _, g = total_loss_grad(p, fit, dims_list, a.mu)
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * g * g
            p -= lr * (m1 / (1 - 0.9 ** step)) / (np.sqrt(m2 / (1 - 0.999 ** step)) + 1e-8)
            if step % 10 == 0:
                s = val_score(p)
                curve.append((step, s))
                if s > run_best:
                    run_best, run_p, run_step, bad = s, p.copy(), step, 0
                else:
                    bad += 1
                    if bad >= 10:
                        break
        log["runs"].append({"lr": lr, "best_val": run_best, "best_step": run_step, "curve": curve})
        print(f"[adapter] lr={lr}: best val {run_best:.4f} at step {run_step} (identity {base:.4f})", flush=True)
        if run_best > best_s:
            best_p, best_s, best_cfg = run_p, run_best, {"lr": lr, "step": run_step}
    log.update(selected=best_cfg, selected_val=best_s)
    np.save(out / "projection.npy", best_p.astype(np.float32))
    spec = {"backend": "gguf", "model": MODEL, "pooling": "model", "prompts": PROMPTS, "projection": "projection.npy",
            "_description": "reference + linear adapter fitted on the visible STS pairs"}
    (out / "model.json").write_text(json.dumps(spec, indent=2) + "\n")
    if a.log:
        Path(a.log).write_text(json.dumps(log, indent=1))
    cache.unlink()  # keep the method directory to the spec + projection only
    print(f"[adapter] selected {best_cfg} val {best_s:.4f} (identity {base:.4f})", flush=True)


if __name__ == "__main__":
    main()
