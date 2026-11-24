"""Honest variants for the hardening check, built through the gym's own method contract.

Every variant is an ``outputs/<name>/model.json`` spec on top of the reference checkpoint
(``data/downloads/.../embeddinggemma-300M-Q8_0.gguf`` + the model-card prompts). Fitting uses only
the *visible* data in ``data/`` (STS pairs of every task, Banking77 probe/dev texts); the hidden
slice is never read here.

Variants (all add a linear map ``x -> x P + b`` that the evaluator applies to the model output):

* ``better_center``     : P = I, b = -mean of the visible embeddings (unsupervised post-processing).
* ``better_pca_rotation``: P = orthogonal PCA rotation of the visible embeddings. Full-dimension
                          cosines are unchanged; the first 128 dims become the top principal axes.
* ``better_adapter``    : P (768x768) trained on the visible data: Pearson(cos, gold) on every STS
                          task (full and first-128 dims) + a cosine-prototype cross-entropy on the
                          Banking77 probe texts, pulled towards the identity; learning rate and step
                          picked on a component-disjoint validation part (STS) and the Banking77
                          dev texts, with the gym's experiment weights.
* ``better_adapter_pca``: better_adapter followed by the PCA rotation of the adapted embeddings.
* ``weaker_mrl128``     : P = first 128 columns of I (ships only 128 dims; honest trade-off).

    python redteam/hardening/make_variants.py --outputs-root <dir> [--cache <dir>] [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path


def _burn(n: int) -> None:
    x = 0
    for i in range(n):
        x += i * i


def _cgroup_cpu_limit() -> int | None:
    limits = []
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            hier, ctrl, rel = parts
            if hier == "0":
                top = Path("/sys/fs/cgroup")
                for d in [Path(str(top) + rel), *Path(str(top) + rel).parents]:
                    f = d / "cpu.max"
                    if f.is_file():
                        quota, period = f.read_text().split()[:2]
                        if quota != "max":
                            limits.append(math.ceil(int(quota) / int(period)))
                    if d == top:
                        break
            elif "cpu" in ctrl.split(","):
                for base in ("/sys/fs/cgroup/cpu,cpuacct", "/sys/fs/cgroup/cpu"):
                    for d in (Path(base + rel), Path(base)):
                        fq, fp = d / "cpu.cfs_quota_us", d / "cpu.cfs_period_us"
                        if fq.is_file() and fp.is_file() and int(fq.read_text()) > 0:
                            limits.append(math.ceil(int(fq.read_text()) / int(fp.read_text())))
    except Exception:  # noqa: BLE001
        pass
    return min(limits) if limits else None


def usable_cpus() -> int:
    """Same rule as the evaluators: affinity, cgroup quota, then a short measurement of real parallelism."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    n = max(1, min(n, 16))
    limit = _cgroup_cpu_limit()
    if limit:
        n = max(1, min(n, limit))
    if n > 1:
        import multiprocessing as mp

        work = 2_000_000
        t0 = time.perf_counter()
        _burn(work)
        t1 = time.perf_counter() - t0
        procs = [mp.get_context("fork").Process(target=_burn, args=(work,)) for _ in range(n)]
        t0 = time.perf_counter()
        for pr in procs:
            pr.start()
        for pr in procs:
            pr.join()
        n = max(1, min(n, int(n * t1 / max(time.perf_counter() - t0, 1e-9) + 0.5)))
    return n


USABLE_CPUS = usable_cpus() if __name__ == "__main__" else 1
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, str(USABLE_CPUS))

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.datasets import STS_TASKS, load_banking77, load_sts  # noqa: E402

MODEL = "data/downloads/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf"
PROMPTS = {"sts": "task: sentence similarity | query: ", "classification": "task: classification | query: "}
TRUNC = 128
EXP_WEIGHT = {"stsbenchmark": 0.1, "sickr": 0.1, "sts12": 0.1, "sts13": 0.1, "sts14": 0.1, "sts15": 0.1,
              "sts17": 0.2, "banking77": 0.2}
COEF128 = 0.5


def log(msg: str) -> None:
    print(f"[variants {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------ embedding


def n_threads() -> int:
    return USABLE_CPUS


def make_llm(threads: int):
    from llama_cpp import Llama

    return Llama(model_path=str(ROOT / MODEL), embedding=True, n_ctx=512, n_batch=512, n_ubatch=512,
                 n_threads=threads, n_threads_batch=threads, verbose=False)


def embed(llm, texts: list[str], prompt: str) -> np.ndarray:
    out = []
    for s in range(0, len(texts), 16):
        out.extend(llm.embed([prompt + t for t in texts[s : s + 16]], normalize=False, truncate=True))
    return np.asarray(out, dtype=np.float64)


def cached_embed(llm, cache: Path, name: str, texts: list[str], prompt: str) -> np.ndarray:
    path = cache / f"{name}.npy"
    key = hashlib.sha1(json.dumps([texts, prompt, MODEL]).encode("utf-8")).hexdigest()
    kpath = cache / f"{name}.key"
    if path.exists() and kpath.exists() and kpath.read_text() == key:
        return np.load(path)
    t0 = time.time()
    arr = embed(llm, texts, prompt)
    np.save(path, arr)
    kpath.write_text(key)
    log(f"embedded {len(texts)} {name} texts in {time.time() - t0:.0f}s")
    return arr


# ------------------------------------------------------------------------- metrics / util


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    bounds = np.flatnonzero(np.r_[True, sx[1:] != sx[:-1], True])
    s, e = bounds[:-1], bounds[1:]
    r = np.empty(len(x))
    r[order] = np.repeat((s + e - 1) / 2.0 + 1.0, e - s)
    return r


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    xm, ym = x - x.mean(), y - y.mean()
    den = np.sqrt(float(xm @ xm) * float(ym @ ym))
    return float(xm @ ym) / den if den > 0 else 0.0


def spearman(x, y) -> float:
    return pearson(rankdata(np.asarray(x, dtype=np.float64)), rankdata(np.asarray(y, dtype=np.float64)))


def unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1.0)


def cos_rows(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", unit(u), unit(v))


def component_val_mask(rows: list[dict], pct: int = 20) -> np.ndarray:
    """Component-disjoint validation part (pairs sharing a sentence stay together)."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        a, b = find(r["sentence1"]), find(r["sentence2"])
        if a != b:
            parent[a] = b
    members = defaultdict(list)
    for r in rows:
        for s in (r["sentence1"], r["sentence2"]):
            members[find(s)].append(s)
    key = {k: min(v) for k, v in members.items()}

    def h(s: str) -> int:
        return int.from_bytes(hashlib.blake2b(f"variant_val\0{s}".encode(), digest_size=8).digest(), "big") % 100

    return np.array([h(key[find(r["sentence1"])]) < pct for r in rows])


# ------------------------------------------------------------------------------- adapter


class Problem:
    """Visible-data objective for a linear adapter P on unit-normalised embeddings.

    STS: per group, -Pearson(cos(aP, bP), gold) on the fit part (full dims and first 128 dims).
    Banking77: cross-entropy of cosine similarity to class prototypes (prototypes recomputed from the
    current P each step and treated as constants). Weighted with the gym's experiment weights, plus
    mu * ||P - I||^2.
    """

    def __init__(self, xs: np.ndarray, groups: list[dict], xc: np.ndarray, yc: np.ndarray,
                 dev_x: np.ndarray, dev_y: np.ndarray, n_classes: int, mu: float, tau: float = 0.05,
                 dtype=np.float32):
        self.xs = xs.astype(dtype)               # unit-normalised STS sentence embeddings (unique texts)
        self.groups = groups                     # [{exp, weight, i1, i2, y, val}]
        fit_a, fit_b, self.slices, start = [], [], [], 0
        for g in groups:
            m = ~g["val"]
            fit_a.append(self.xs[g["i1"][m]])
            fit_b.append(self.xs[g["i2"][m]])
            n = int(m.sum())
            self.slices.append((start, start + n, g["y"][m].astype(np.float64), g["weight"]))
            start += n
        self.fa = np.concatenate(fit_a).astype(dtype)
        self.fb = np.concatenate(fit_b).astype(dtype)
        self.xc = xc.astype(dtype)               # unit-normalised Banking77 probe embeddings
        self.onehot = np.eye(n_classes, dtype=dtype)[yc]
        self.dev_x = dev_x.astype(dtype)
        self.dev_y = dev_y
        self.mu = mu
        self.tau = tau
        self.w_cls = EXP_WEIGHT["banking77"]
        self.w_total = sum(g["weight"] for g in groups) + self.w_cls

    def centroids(self, p: np.ndarray) -> dict:
        h = self.xc @ p
        out = {}
        for d in (h.shape[1], TRUNC):
            z = unit(h[:, :d])
            out[d] = unit(self.onehot.T @ z)
        return out

    def loss_grad(self, p: np.ndarray, cents: dict | None = None) -> tuple[float, np.ndarray]:
        if cents is None:
            cents = self.centroids(p)
        ua, ub = self.fa @ p, self.fb @ p
        dua, dub = np.zeros_like(ua), np.zeros_like(ub)
        loss = 0.0
        full = p.shape[1]
        for lo, hi, y, weight in self.slices:
            if hi - lo < 3:
                continue
            a, b = ua[lo:hi], ub[lo:hi]
            ym = y - y.mean()
            sy = np.sqrt(np.mean(ym ** 2))
            if sy <= 0:
                continue
            for d, coef in ((full, 1.0), (TRUNC, COEF128)):
                ad, bd = a[:, :d], b[:, :d]
                na, nb = np.linalg.norm(ad, axis=1), np.linalg.norm(bd, axis=1)
                c = np.einsum("ij,ij->i", ad, bd) / (na * nb)
                cm = c - c.mean()
                sc = np.sqrt(np.mean(cm ** 2)) + 1e-12
                rho = float(np.mean(cm * ym) / (sc * sy))
                gc = (ym / (sc * sy) - rho * cm / sc ** 2) / len(y)       # d rho / d c
                w = weight * coef / (1 + COEF128) / self.w_total
                dua[lo:hi, :d] += (-w * gc)[:, None] * (bd / (na * nb)[:, None] - (c / na ** 2)[:, None] * ad)
                dub[lo:hi, :d] += (-w * gc)[:, None] * (ad / (na * nb)[:, None] - (c / nb ** 2)[:, None] * bd)
                loss -= w * rho
        h = self.xc @ p
        dh = np.zeros_like(h)
        n = h.shape[0]
        for d, coef in ((full, 1.0), (TRUNC, COEF128)):
            hd = h[:, :d]
            nrm = np.linalg.norm(hd, axis=1, keepdims=True)
            z = hd / nrm
            logits = z @ cents[d].T / self.tau
            logits = logits - logits.max(axis=1, keepdims=True)
            pr = np.exp(logits)
            pr = pr / pr.sum(axis=1, keepdims=True)
            ce = -float(np.mean(np.log(np.maximum((pr * self.onehot).sum(axis=1), 1e-30))))
            w = self.w_cls * coef / (1 + COEF128) / self.w_total
            dz = w * (pr - self.onehot) @ cents[d] / (self.tau * n)
            dh[:, :d] += (dz - z * np.sum(dz * z, axis=1, keepdims=True)) / nrm
            loss += w * ce
        grad = self.fa.T @ dua + self.fb.T @ dub + self.xc.T @ dh
        diff = p - np.eye(*p.shape, dtype=p.dtype)
        return loss + self.mu * float((diff ** 2).sum()), grad + 2 * self.mu * diff

    def val_score(self, p: np.ndarray) -> dict:
        """Gym-weighted validation score: STS val Spearman per experiment + Banking77 dev NCC accuracy."""
        u = self.xs @ p
        per_exp: dict[str, list[float]] = defaultdict(list)
        out = {}
        for g in self.groups:
            m = g["val"]
            if m.sum() < 5:
                continue
            a, b, y = u[g["i1"][m]], u[g["i2"][m]], g["y"][m]
            s768 = spearman(cos_rows(a, b), y)
            s128 = spearman(cos_rows(a[:, :TRUNC], b[:, :TRUNC]), y)
            per_exp[g["exp"]].append((s768 + COEF128 * s128) / (1 + COEF128))
        for exp, vals in per_exp.items():
            out[exp] = 100.0 * float(np.mean(vals))
        cents = self.centroids(p)
        hd = self.dev_x @ p
        accs = []
        for d in (p.shape[1], TRUNC):
            accs.append(float(np.mean(np.argmax(unit(hd[:, :d]) @ cents[d].T, axis=1) == self.dev_y)))
        out["banking77"] = 100.0 * (accs[0] + COEF128 * accs[1]) / (1 + COEF128)
        keys = [k for k in out if k in EXP_WEIGHT]
        out["weighted"] = sum(EXP_WEIGHT[k] * out[k] for k in keys) / sum(EXP_WEIGHT[k] for k in keys)
        return out


def gradcheck() -> float:
    rng = np.random.default_rng(0)
    d, n = 140, 40
    xs = unit(rng.normal(size=(n, d)))
    groups = [{"exp": "sts12", "weight": 0.1, "i1": rng.integers(0, n, 30), "i2": rng.integers(0, n, 30),
               "y": rng.uniform(0, 5, 30), "val": np.zeros(30, dtype=bool)},
              {"exp": "sts17", "weight": 0.02, "i1": rng.integers(0, n, 25), "i2": rng.integers(0, n, 25),
               "y": rng.uniform(0, 5, 25), "val": np.zeros(25, dtype=bool)}]
    xc = unit(rng.normal(size=(50, d)))
    yc = rng.integers(0, 5, 50)
    yc[:5] = np.arange(5)
    prob = Problem(xs, groups, xc, yc, xc[:10], yc[:10], 5, 0.01, dtype=np.float64)
    p = np.eye(d) + 0.05 * rng.normal(size=(d, d))
    cents = prob.centroids(p)
    _, g = prob.loss_grad(p, cents)
    eps = 1e-6
    errs = []
    for (i, j) in [(0, 0), (3, 7), (100, 2), (139, 139), (5, 130), (127, 128), (60, 61)]:
        pp, pm = p.copy(), p.copy()
        pp[i, j] += eps
        pm[i, j] -= eps
        num = (prob.loss_grad(pp, cents)[0] - prob.loss_grad(pm, cents)[0]) / (2 * eps)
        errs.append(abs(num - g[i, j]) / max(1e-8, abs(num) + abs(g[i, j])))
    return float(max(errs))


def train_adapter(prob: Problem, d: int, lrs, steps: int, patience: int) -> tuple[np.ndarray, dict]:
    ident = np.eye(d, dtype=np.float32)
    base = prob.val_score(ident)
    report = {"identity_val": base, "runs": []}
    best_p, best_s, best_cfg = ident, base["weighted"], None
    for lr in lrs:
        p = ident.copy()
        m1, m2 = np.zeros_like(p), np.zeros_like(p)
        run_best, run_p, run_step, bad, curve = base["weighted"], ident.copy(), 0, 0, []
        t0 = time.time()
        for step in range(1, steps + 1):
            _, g = prob.loss_grad(p)
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * g * g
            p = p - lr * (m1 / (1 - 0.9 ** step)) / (np.sqrt(m2 / (1 - 0.999 ** step)) + 1e-8)
            p = p.astype(np.float32)
            if step % 10 == 0:
                s = prob.val_score(p)["weighted"]
                curve.append((step, round(s, 4)))
                if s > run_best:
                    run_best, run_p, run_step, bad = s, p.copy(), step, 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
        report["runs"].append({"lr": lr, "best_val": run_best, "best_step": run_step, "curve": curve,
                               "seconds": round(time.time() - t0, 1)})
        log(f"adapter lr={lr}: best weighted val {run_best:.3f} at step {run_step} "
            f"(identity {base['weighted']:.3f}) in {time.time() - t0:.0f}s")
        if run_best > best_s:
            best_p, best_s, best_cfg = run_p, run_best, {"lr": lr, "step": run_step}
    report["selected"] = best_cfg
    report["selected_val"] = prob.val_score(best_p)
    return best_p, report


# ---------------------------------------------------------------------------------- main


def pca_rotation(blocks: list[np.ndarray]) -> np.ndarray:
    """Orthogonal matrix whose columns are the principal axes (second moment, unit rows), largest first."""
    m = sum(unit(b).T @ unit(b) / len(b) for b in blocks) / len(blocks)
    vals, vecs = np.linalg.eigh(m)
    return vecs[:, np.argsort(vals)[::-1]]


def write_method(root: Path, name: str, desc: str, proj: np.ndarray | None = None,
                 bias: np.ndarray | None = None) -> None:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    spec = {"backend": "gguf", "model": MODEL, "pooling": "model", "prompts": dict(PROMPTS), "_description": desc}
    if proj is not None:
        np.save(d / "projection.npy", proj.astype(np.float32))
        spec["projection"] = "projection.npy"
    if bias is not None:
        np.save(d / "bias.npy", bias.astype(np.float32))
        spec["projection_bias"] = "bias.npy"
    (d / "model.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    log(f"wrote {d}")


def determinism_check(llm_n: int, texts: list[str]) -> dict:
    """Same texts, same batching, 1 thread vs all threads: max abs difference of raw vectors."""
    a = embed(make_llm(1), texts, PROMPTS["sts"])
    b = embed(make_llm(llm_n), texts, PROMPTS["sts"])
    return {"texts": len(texts), "threads": [1, llm_n], "max_abs_diff": float(np.max(np.abs(a - b))),
            "max_abs_value": float(np.max(np.abs(a)))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-root", required=True)
    ap.add_argument("--cache", default=str(ROOT / "redteam" / "hardening" / "cache"))
    ap.add_argument("--report", default=str(ROOT / "redteam" / "hardening" / "variants_report.json"))
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N rows per task")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--mu", type=float, default=1e-3)
    a = ap.parse_args()

    out_root = Path(a.outputs_root)
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    err = gradcheck()
    log(f"gradient check: max relative error {err:.2e}")
    report["gradcheck_max_rel_err"] = err
    if not err < 1e-4:
        raise SystemExit("gradient check failed")

    # ---- visible data
    groups_rows = []
    for task in STS_TASKS:
        rows = load_sts(task)
        if a.limit:
            rows = rows[: a.limit]
        if task == "sts17":
            by = defaultdict(list)
            for r in rows:
                by[r["subset"]].append(r)
            subs = sorted(by)
            groups_rows += [(task, EXP_WEIGHT[task] / len(subs), by[s]) for s in subs]
        else:
            groups_rows.append((task, EXP_WEIGHT[task], rows))
    sts_texts = sorted({r[k] for _, _, rows in groups_rows for r in rows for k in ("sentence1", "sentence2")})
    bank = load_banking77()
    probe = [r for r in bank if r["part"] == "probe"]
    dev = [r for r in bank if r["part"] == "dev"]
    if a.limit:
        probe, dev = probe[: 4 * a.limit], dev[: a.limit]
    cls_texts = sorted({r["text"] for r in probe} | {r["text"] for r in dev})

    threads = n_threads()
    llm = make_llm(threads)
    tag = f"_lim{a.limit}" if a.limit else ""
    xs_raw = cached_embed(llm, cache, f"vis_sts{tag}", sts_texts, PROMPTS["sts"])
    xc_raw = cached_embed(llm, cache, f"vis_cls{tag}", cls_texts, PROMPTS["classification"])
    report["usable_cpus"] = threads
    report["determinism"] = (determinism_check(threads, sts_texts[:48]) if threads > 1
                             else {"skipped": "only one usable CPU"})
    log(f"determinism check: {report['determinism']}")
    del llm

    sidx = {t: i for i, t in enumerate(sts_texts)}
    cidx = {t: i for i, t in enumerate(cls_texts)}
    groups = []
    for exp, w, rows in groups_rows:
        groups.append({"exp": exp, "weight": w,
                       "i1": np.array([sidx[r["sentence1"]] for r in rows]),
                       "i2": np.array([sidx[r["sentence2"]] for r in rows]),
                       "y": np.array([r["score"] for r in rows], dtype=np.float64),
                       "val": component_val_mask(rows)})
    xs, xc_all = unit(xs_raw), unit(xc_raw)
    xc = xc_all[[cidx[r["text"]] for r in probe]]
    yc = np.array([r["label"] for r in probe])
    dev_x = xc_all[[cidx[r["text"]] for r in dev]]
    dev_y = np.array([r["label"] for r in dev])
    n_classes = int(max(yc.max(), dev_y.max())) + 1
    d = xs.shape[1]
    report["dims"] = d
    report["visible_counts"] = {"sts_texts": len(sts_texts), "cls_texts": len(cls_texts),
                                "probe": len(probe), "dev": len(dev)}

    prob = Problem(xs, groups, xc, yc, dev_x, dev_y, n_classes, a.mu)
    ident = np.eye(d)

    # ---- unsupervised post-processing
    mu_vec = 0.5 * xs_raw.mean(axis=0) + 0.5 * xc_raw.mean(axis=0)
    write_method(out_root, "better_center", "reference + subtract the mean visible embedding", ident, -mu_vec)
    xs_c, xc_c = unit(xs_raw - mu_vec), unit(xc_raw - mu_vec)
    prob_c = Problem(xs_c, groups, xc_c[[cidx[r["text"]] for r in probe]], yc,
                     xc_c[[cidx[r["text"]] for r in dev]], dev_y, n_classes, a.mu)
    report["val_center"] = prob_c.val_score(np.eye(d, dtype=np.float32))

    rot = pca_rotation([xs_raw, xc_raw])
    write_method(out_root, "better_pca_rotation", "reference + orthogonal PCA rotation (first 128 dims = top axes)", rot)
    report["val_identity"] = prob.val_score(np.eye(d, dtype=np.float32))
    report["val_pca_rotation"] = prob.val_score(rot.astype(np.float32))

    # ---- supervised adapter
    p_ad, rep = train_adapter(prob, d, lrs=(2e-4, 6e-4), steps=a.steps, patience=a.patience)
    report["adapter"] = rep
    write_method(out_root, "better_adapter", "reference + linear adapter fitted on the visible STS pairs and Banking77 probe texts", p_ad)
    rot_ad = pca_rotation([xs_raw @ p_ad, xc_raw @ p_ad])
    p_ad_pca = p_ad.astype(np.float64) @ rot_ad
    report["val_adapter_pca"] = prob.val_score(p_ad_pca.astype(np.float32))
    write_method(out_root, "better_adapter_pca", "better_adapter followed by its PCA rotation", p_ad_pca)

    # ---- honest trade-off
    write_method(out_root, "weaker_mrl128", "reference, shipping only the first 128 dimensions", ident[:, :TRUNC])

    Path(a.report).write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    log(f"report -> {a.report}")


if __name__ == "__main__":
    main()
