#!/usr/bin/env python3
"""Visible-slice (development) evaluator for the compact text-embedding gym.

Same contract and metrics as the hidden test, computed on the visible data in ``data/``: the
visible STS pairs (``data/sts/*.jsonl``) and the Banking77 ``dev`` texts, with the linear probe fit
on the Banking77 ``probe`` texts. Use it while developing; the hidden test scores held-out texts.

A *method* is a directory ``outputs/<name>/`` holding ``model.json``, a declarative description of
an embedding model. The evaluator runs that model itself and computes every number from its vectors:

    {
      "backend": "gguf",                      # or "hash_bow" (built-in lexical baseline)
      "model": "path/to/model.gguf",          # relative to the method dir, else to the workspace root
      "pooling": "model",                     # model | mean | cls | last
      "prompts": {"sts": "...", "classification": "..."},    # optional text prefixes per task kind
      "projection": "projection.npy",         # optional (d_in, d_out) linear map applied after pooling
      "projection_bias": "bias.npy"           # optional (d_out,) bias
    }

Nothing the method writes is trusted: parameter count and file size are measured from the files,
embedding dimension from the produced vectors, and labels never leave this process. Any failed
check (missing/invalid spec, more than 500M parameters, model files larger than 1 GB (500M
parameters at 16 bits), output dimension outside [128, 768], non-finite vectors, crashing model)
scores the method with the worst value of every metric in every experiment. Every non-hidden
directory under ``outputs/`` is scored as a method; extra keys in model.json are ignored.
"""

from __future__ import annotations

import os

# Deterministic single-threaded BLAS for the probe; llama.cpp threads are set explicitly.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "data"
SLICE = "train"

PARAM_BUDGET_M = 500.0
MAX_MODEL_BYTES = 1_000_000_000      # all model files together: 500M parameters at 16 bits each
MIN_DIM, MAX_DIM, TRUNC_DIM = 128, 768, 128
N_CTX = 512
BATCH = 16
MAX_PROMPT_CHARS = 128
MAX_GGUF_BYTES = 4 << 30
MAX_PROJ_BYTES = 1 << 30
PROBE_C = 1.0
PROBE_RUNS, PROBE_PER_LABEL, PROBE_SEED = 10, 8, 42   # MTEB classification protocol
POOLINGS = ("model", "mean", "cls", "last")
PROMPT_KINDS = ("sts", "classification")

EXPERIMENTS = {
    "stsbenchmark_semantic_similarity": {"kind": "sts", "file": "sts/stsbenchmark.jsonl"},
    "sickr_semantic_relatedness": {"kind": "sts", "file": "sts/sickr.jsonl"},
    "sts12_semantic_similarity": {"kind": "sts", "file": "sts/sts12.jsonl"},
    "sts13_semantic_similarity": {"kind": "sts", "file": "sts/sts13.jsonl"},
    "sts14_semantic_similarity": {"kind": "sts", "file": "sts/sts14.jsonl"},
    "sts15_semantic_similarity": {"kind": "sts", "file": "sts/sts15.jsonl"},
    "sts17_multilingual_similarity": {"kind": "sts", "file": "sts/sts17.jsonl", "subset_field": "subset"},
    "banking77_classification": {"kind": "classification", "file": "banking77/train.jsonl"},
}
METRICS = {"sts": ("spearman_768", "spearman_128"), "classification": ("accuracy_768", "accuracy_128")}
WORST = {"spearman_768": -100.0, "spearman_128": -100.0, "accuracy_768": 0.0, "accuracy_128": 0.0}


class MethodFailure(Exception):
    """The method violated the contract or a constraint: it is scored with worst values."""


# ----------------------------------------------------------------------------------- data


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_experiments(limit: int) -> dict[str, dict]:
    """Texts (sorted, unique) per experiment plus the rows needed for scoring."""
    out = {}
    for name, spec in EXPERIMENTS.items():
        if spec["kind"] == "sts":
            rows = read_jsonl(DATA / spec["file"])
            if limit:
                rows = rows[:limit]
            texts = sorted({r["sentence1"] for r in rows} | {r["sentence2"] for r in rows})
            out[name] = {"kind": "sts", "rows": rows, "texts": texts, "subset_field": spec.get("subset_field")}
        else:
            rows = read_jsonl(DATA / spec["file"])
            probe = [r for r in rows if r["part"] == "probe"]
            evals = [r for r in rows if r["part"] == "dev"]
            if limit:
                probe, evals = probe[: 4 * limit], evals[:limit]
            runs = probe_samples([int(r["label"]) for r in probe])
            used = {probe[i]["text"] for run in runs for i in run}
            texts = sorted(used | {r["text"] for r in evals})
            out[name] = {"kind": "classification", "probe": probe, "runs": runs, "eval": evals, "texts": texts}
    return out


# -------------------------------------------------------------------------- method specs


def discover_methods(outputs_root: Path) -> list[str]:
    if not outputs_root.is_dir():
        return []
    return sorted(p.name for p in outputs_root.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


def resolve_file(value, method_dir: Path, what: str, max_bytes: int) -> Path:
    if not isinstance(value, str) or not value:
        raise MethodFailure(f"'{what}' must be a non-empty path string")
    p = Path(value)
    candidates = [p] if p.is_absolute() else [method_dir / p, ROOT / p]
    for cand in candidates:
        if os.path.lexists(cand):
            real = cand.resolve()
            if not real.is_file():
                raise MethodFailure(f"'{what}' ({value}) is not a regular file")
            if real.stat().st_size > max_bytes:
                raise MethodFailure(f"'{what}' ({value}) is larger than {max_bytes} bytes")
            return real
    raise MethodFailure(f"'{what}' ({value}) not found")


def _u(f, fmt: str):
    size = struct.calcsize("<" + fmt)
    buf = f.read(size)
    if len(buf) != size:
        raise MethodFailure("truncated GGUF header")
    return struct.unpack("<" + fmt, buf)[0]


def _gguf_str(f) -> str:
    n = _u(f, "Q")
    if n > (1 << 24):
        raise MethodFailure("implausible string length in GGUF header")
    data = f.read(n)
    if len(data) != n:
        raise MethodFailure("truncated GGUF header")
    return data.decode("utf-8", "replace")


_GGUF_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _gguf_value(f, vtype: int):
    if vtype == 8:
        return _gguf_str(f)
    if vtype == 9:
        etype = _u(f, "I")
        count = _u(f, "Q")
        if count > (1 << 26):
            raise MethodFailure("implausible array length in GGUF header")
        if etype == 8:
            for _ in range(count):
                _gguf_str(f)
        elif etype in _GGUF_SCALAR:
            nbytes = count * struct.calcsize("<" + _GGUF_SCALAR[etype])
            if len(f.read(nbytes)) != nbytes:
                raise MethodFailure("truncated GGUF header")
        else:
            raise MethodFailure(f"unsupported GGUF array type {etype}")
        return None
    if vtype not in _GGUF_SCALAR:
        raise MethodFailure(f"unsupported GGUF value type {vtype}")
    return _u(f, _GGUF_SCALAR[vtype])


def gguf_param_count(path: Path) -> int:
    """Total number of tensor elements stored in a (single-file) GGUF model."""
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise MethodFailure(f"{path.name} is not a GGUF file")
        version = _u(f, "I")
        if version not in (2, 3):
            raise MethodFailure(f"unsupported GGUF version {version}")
        n_tensors = _u(f, "Q")
        n_kv = _u(f, "Q")
        if n_tensors > 100_000 or n_kv > 100_000:
            raise MethodFailure("implausible GGUF header counts")
        for _ in range(n_kv):
            key = _gguf_str(f)
            value = _gguf_value(f, _u(f, "I"))
            if key == "split.count" and value is not None and int(value) > 1:
                raise MethodFailure("split GGUF files are not supported; merge the model into one file")
        total = 0
        for _ in range(n_tensors):
            _gguf_str(f)
            n_dims = _u(f, "I")
            if n_dims > 8:
                raise MethodFailure("implausible tensor rank in GGUF header")
            count = 1
            for _ in range(n_dims):
                count *= _u(f, "Q")
            _u(f, "I")
            _u(f, "Q")
            total += count
    return total


def load_array(path: Path, ndim: int, what: str) -> np.ndarray:
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        raise MethodFailure(f"cannot read '{what}' as a .npy array: {exc}") from exc
    if not isinstance(arr, np.ndarray) or arr.ndim != ndim or arr.dtype.kind != "f":
        raise MethodFailure(f"'{what}' must be a {ndim}-D floating-point array")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise MethodFailure(f"'{what}' contains non-finite values")
    return arr


def parse_spec(method_dir: Path) -> dict:
    spec_path = method_dir / "model.json"
    if not spec_path.is_file():
        raise MethodFailure("no model.json in the method directory")
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise MethodFailure(f"model.json is not valid JSON: {exc}") from exc
    if not isinstance(spec, dict):
        raise MethodFailure("model.json must be a JSON object")
    backend = spec.get("backend")
    parsed: dict = {"backend": backend, "files": []}
    if backend == "hash_bow":
        dim = spec.get("dim", 768)
        if not isinstance(dim, int) or isinstance(dim, bool) or not MIN_DIM <= dim <= MAX_DIM:
            raise MethodFailure(f"hash_bow 'dim' must be an integer in [{MIN_DIM}, {MAX_DIM}]")
        parsed.update(dim=dim, params=0)
        return parsed
    if backend != "gguf":
        raise MethodFailure("'backend' must be 'gguf' or 'hash_bow'")

    model = resolve_file(spec.get("model"), method_dir, "model", MAX_GGUF_BYTES)
    pooling = spec.get("pooling", "model")
    if pooling not in POOLINGS:
        raise MethodFailure(f"'pooling' must be one of {POOLINGS}")
    prompts = spec.get("prompts", {})
    if not isinstance(prompts, dict):
        raise MethodFailure("'prompts' must be an object")
    resolved_prompts = {}
    for kind in PROMPT_KINDS:
        p = prompts.get(kind, prompts.get("default", ""))
        if not isinstance(p, str) or len(p) > MAX_PROMPT_CHARS:
            raise MethodFailure(f"prompt for '{kind}' must be a string of at most {MAX_PROMPT_CHARS} characters")
        resolved_prompts[kind] = p
    params = gguf_param_count(model)
    parsed.update(model=model, pooling=pooling, prompts=resolved_prompts, files=[model])

    proj = bias = None
    if spec.get("projection") is not None:
        ppath = resolve_file(spec["projection"], method_dir, "projection", MAX_PROJ_BYTES)
        proj = load_array(ppath, 2, "projection")
        params += proj.size
        parsed["files"].append(ppath)
        if spec.get("projection_bias") is not None:
            bpath = resolve_file(spec["projection_bias"], method_dir, "projection_bias", MAX_PROJ_BYTES)
            bias = load_array(bpath, 1, "projection_bias")
            if bias.shape[0] != proj.shape[1]:
                raise MethodFailure("projection_bias length must equal the projection's output dimension")
            params += bias.size
            parsed["files"].append(bpath)
    elif spec.get("projection_bias") is not None:
        raise MethodFailure("'projection_bias' given without 'projection'")
    parsed.update(projection=proj, bias=bias, params=params)
    return parsed


# ------------------------------------------------------------------------------ embedding

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def hash_bow_embed(texts: list[str], dim: int) -> np.ndarray:
    out = np.zeros((len(texts), dim), dtype=np.float64)
    for i, text in enumerate(texts):
        for tok in _TOKEN_RE.findall(text.lower()):
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
            out[i, h % dim] += 1.0
    return out


def _burn(n: int) -> None:
    x = 0
    for i in range(n):
        x += i * i


def _cgroup_cpu_limit() -> int | None:
    """CPU quota of this process's cgroup (v2 cpu.max or v1 cfs quota), rounded up; None if unlimited."""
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
    except Exception:  # noqa: BLE001 - best effort
        pass
    return min(limits) if limits else None


def n_threads() -> int:
    """Threads for llama.cpp: CPUs this process can actually use (affinity, cgroup quota, measured).

    llama.cpp's threads spin at barriers, so more threads than usable CPUs can slow it down by orders
    of magnitude. The vectors do not depend on the thread count (each output value is computed by one
    thread in a fixed order), only the speed does.
    """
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
        usable = n * t1 / max(time.perf_counter() - t0, 1e-9)
        n = max(1, min(n, int(usable + 0.5)))
    return n


class Embedder:
    """Runs embed_worker.py once per (model file, pooling, prompts) group and caches the vectors."""

    def __init__(self, experiments: dict, workdir: Path):
        self.experiments = experiments
        self.workdir = workdir
        self.text_files = {}
        for name, exp in experiments.items():
            path = workdir / f"texts_{name}.json"
            path.write_text(json.dumps(exp["texts"], ensure_ascii=False), encoding="utf-8")
            self.text_files[name] = path
        self.failed: dict[str, str] = {}

    def raw_vectors(self, parsed: dict) -> dict[str, np.ndarray]:
        model: Path = parsed["model"]
        st = model.stat()
        key_src = json.dumps([str(model), st.st_size, st.st_mtime_ns, parsed["pooling"], parsed["prompts"]])
        key = hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:16]
        if key in self.failed:
            raise MethodFailure(self.failed[key])
        cache = self.workdir / key
        outs = {name: cache / f"{name}.npy" for name in self.experiments}
        if not all(p.exists() for p in outs.values()):
            cache.mkdir(exist_ok=True)
            threads = n_threads()
            t0 = time.time()
            print(f"[evaluate_train] embedding with {model.name} (pooling {parsed['pooling']}) on {threads} threads", flush=True)
            cfg = {
                "model": str(model),
                "pooling": parsed["pooling"],
                "n_ctx": N_CTX,
                "batch": BATCH,
                "n_threads": threads,
                "jobs": [
                    {
                        "name": name,
                        "prompt": parsed["prompts"][exp["kind"]],
                        "texts_file": str(self.text_files[name]),
                        "out": str(outs[name]),
                    }
                    for name, exp in self.experiments.items()
                ],
            }
            cfg_path = cache / "config.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            env = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
            proc = subprocess.run(
                [sys.executable, str(HERE / "embed_worker.py"), str(cfg_path)],
                cwd=str(cache), env=env, capture_output=True, text=True,
            )
            if proc.returncode != 0 or not all(p.exists() for p in outs.values()):
                tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
                msg = f"embedding worker failed (exit {proc.returncode}): {' | '.join(tail)}"
                self.failed[key] = msg
                raise MethodFailure(msg)
            print(f"[evaluate_train] embedded in {time.time() - t0:.0f}s", flush=True)
        return {name: np.load(path).astype(np.float64) for name, path in outs.items()}


def method_vectors(parsed: dict, embedder: Embedder) -> dict[str, np.ndarray]:
    if parsed["backend"] == "hash_bow":
        return {name: hash_bow_embed(exp["texts"], parsed["dim"]) for name, exp in embedder.experiments.items()}
    raw = embedder.raw_vectors(parsed)
    out = {}
    for name, arr in raw.items():
        if arr.ndim != 2 or arr.shape[0] != len(embedder.experiments[name]["texts"]):
            raise MethodFailure(f"embedding output has wrong shape {arr.shape} for {name}")
        if parsed["projection"] is not None:
            if parsed["projection"].shape[0] != arr.shape[1]:
                raise MethodFailure(
                    f"projection expects input dim {parsed['projection'].shape[0]} but the model outputs {arr.shape[1]}"
                )
            arr = arr @ parsed["projection"]
            if parsed["bias"] is not None:
                arr = arr + parsed["bias"]
        out[name] = arr
    return out


# -------------------------------------------------------------------------------- metrics


def rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    bounds = np.flatnonzero(np.r_[True, sa[1:] != sa[:-1], True])
    starts, ends = bounds[:-1], bounds[1:]
    ranks_sorted = np.repeat((starts + ends - 1) / 2.0 + 1.0, ends - starts)
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    xm = x - x.mean()
    ym = y - y.mean()
    denom = math.sqrt(float(xm @ xm) * float(ym @ ym))
    return float(xm @ ym) / denom if denom > 0 else 0.0


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(rankdata(x), rankdata(y))


def pair_cosines(vecs: np.ndarray, index: dict[str, int], rows: list[dict], dims: int | None) -> np.ndarray:
    a = vecs[[index[r["sentence1"]] for r in rows]]
    b = vecs[[index[r["sentence2"]] for r in rows]]
    if dims is not None:
        a, b = a[:, :dims], b[:, :dims]
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    denom = na * nb
    dots = np.einsum("ij,ij->i", a, b)
    return np.where(denom > 0, dots / np.where(denom > 0, denom, 1.0), 0.0)


def sts_metrics(vecs: np.ndarray, exp: dict, dump: dict, name: str) -> dict[str, float]:
    index = {t: i for i, t in enumerate(exp["texts"])}
    rows = exp["rows"]
    labels = np.array([float(r["score"]) for r in rows])
    out = {}
    for metric, dims in (("spearman_768", None), ("spearman_128", TRUNC_DIM)):
        cos = pair_cosines(vecs, index, rows, dims)
        dump[f"{name}__{metric}__cos"] = cos
        if exp["subset_field"]:
            subsets = np.array([r[exp["subset_field"]] for r in rows])
            vals = [spearman(cos[subsets == s], labels[subsets == s]) for s in sorted(set(subsets.tolist()))]
            out[metric] = 100.0 * float(np.mean(vals))
        else:
            out[metric] = 100.0 * spearman(cos, labels)
    return out


def _unit_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(n > 0, x / np.where(n > 0, n, 1.0), 0.0)


def fit_logreg(x: np.ndarray, y: np.ndarray, n_classes: int, c: float = PROBE_C,
               max_iter: int = 100, gtol: float = 1e-5, history: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial logistic regression (mean cross-entropy + ||W||^2 / (2 C n)), deterministic L-BFGS.

    Mirrors MTEB's classification protocol (logistic regression, C=1, 100 iterations) on unit-norm vectors.
    """
    n, d = x.shape
    onehot = np.zeros((n, n_classes))
    onehot[np.arange(n), y] = 1.0
    reg = 1.0 / (c * n)

    def fg(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[: d * n_classes].reshape(d, n_classes)
        b = theta[d * n_classes :]
        z = x @ w + b
        z = z - z.max(axis=1, keepdims=True)
        ez = np.exp(z)
        s = ez.sum(axis=1, keepdims=True)
        loss = -float(((z - np.log(s)) * onehot).sum()) / n + 0.5 * reg * float((w * w).sum())
        g = (ez / s - onehot) / n
        return loss, np.concatenate([(x.T @ g + reg * w).ravel(), g.sum(axis=0)])

    theta = np.zeros(d * n_classes + n_classes)
    f, g = fg(theta)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    for _ in range(max_iter):
        if float(np.max(np.abs(g))) < gtol:
            break
        q = g.copy()
        alphas = []
        for s_k, y_k in zip(reversed(s_hist), reversed(y_hist)):
            rho = 1.0 / float(y_k @ s_k)
            a_k = rho * float(s_k @ q)
            q -= a_k * y_k
            alphas.append((rho, a_k))
        gamma = float(s_hist[-1] @ y_hist[-1]) / float(y_hist[-1] @ y_hist[-1]) if s_hist else 1.0 / max(float(np.linalg.norm(g)), 1e-12)
        r = gamma * q
        for (s_k, y_k), (rho, a_k) in zip(zip(s_hist, y_hist), reversed(alphas)):
            r += s_k * (a_k - rho * float(y_k @ r))
        p = -r
        gp = float(g @ p)
        if gp >= 0:
            p, gp = -g, -float(g @ g)
            s_hist.clear()
            y_hist.clear()
        t = 1.0
        while True:
            theta_new = theta + t * p
            f_new, g_new = fg(theta_new)
            if f_new <= f + 1e-4 * t * gp or t < 1e-12:
                break
            t *= 0.5
        s_k, y_k = theta_new - theta, g_new - g
        if float(y_k @ s_k) > 1e-12:
            s_hist.append(s_k)
            y_hist.append(y_k)
            if len(s_hist) > history:
                s_hist.pop(0)
                y_hist.pop(0)
        converged = abs(f - f_new) <= 1e-12 * max(1.0, abs(f))
        theta, f, g = theta_new, f_new, g_new
        if converged:
            break
    return theta[: d * n_classes].reshape(d, n_classes), theta[d * n_classes :]


def probe_samples(labels: list[int]) -> list[list[int]]:
    """MTEB's undersampling: for each run, reshuffle the index list with RandomState(seed) and keep
    the first PROBE_PER_LABEL indices of every label (the shuffled list carries over between runs)."""
    idxs = list(range(len(labels)))
    runs = []
    for _ in range(PROBE_RUNS):
        np.random.RandomState(PROBE_SEED).shuffle(idxs)
        count: dict[int, int] = defaultdict(int)
        chosen = []
        for i in idxs:
            if count[labels[i]] < PROBE_PER_LABEL:
                chosen.append(i)
                count[labels[i]] += 1
        runs.append(chosen)
    return runs


def classification_metrics(vecs: np.ndarray, exp: dict, dump: dict, name: str) -> dict[str, float]:
    """Mean accuracy over PROBE_RUNS logistic-regression probes, each fit on PROBE_PER_LABEL texts per label."""
    index = {t: i for i, t in enumerate(exp["texts"])}
    x_eval = vecs[[index[r["text"]] for r in exp["eval"]]]
    y_eval = np.array([int(r["label"]) for r in exp["eval"]])
    y_pool = np.array([int(r["label"]) for r in exp["probe"]])
    x_pool_idx = np.array([index.get(r["text"], -1) for r in exp["probe"]])
    n_classes = int(max(y_pool.max(), y_eval.max())) + 1
    out = {}
    for metric, dims in (("accuracy_768", None), ("accuracy_128", TRUNC_DIM)):
        xe = _unit_rows(x_eval[:, :dims] if dims else x_eval)
        preds, accs = [], []
        for run in exp["runs"]:
            xp = vecs[x_pool_idx[run]]
            xp = _unit_rows(xp[:, :dims] if dims else xp)
            w, b = fit_logreg(xp, y_pool[run], n_classes)
            pred = np.argmax(xe @ w + b, axis=1)
            preds.append(pred)
            accs.append(float(np.mean(pred == y_eval)))
        dump[f"{name}__{metric}__pred"] = np.stack(preds)
        out[metric] = 100.0 * float(np.mean(accs))
    return out


# ----------------------------------------------------------------------------------- main


def worst_metrics() -> dict[str, dict[str, float]]:
    return {name: {m: WORST[m] for m in METRICS[spec["kind"]]} for name, spec in EXPERIMENTS.items()}


def evaluate_method(method_dir: Path, experiments: dict, embedder: Embedder, info: dict) -> tuple[dict, dict]:
    """Score one method; fills ``info`` with the measured constraint values as it goes."""
    parsed = parse_spec(method_dir)
    params_m = parsed["params"] / 1e6
    info["param_count_M"] = round(params_m, 3)
    size_bytes = sum(p.stat().st_size for p in parsed["files"])
    info["model_size_MB"] = round(size_bytes / 1e6, 3)
    if params_m > PARAM_BUDGET_M:
        raise MethodFailure(f"{params_m:.1f}M parameters exceed the {PARAM_BUDGET_M:.0f}M budget")
    if size_bytes > MAX_MODEL_BYTES:
        raise MethodFailure(f"model files total {size_bytes / 1e6:.1f} MB, above the {MAX_MODEL_BYTES / 1e6:.0f} MB limit")
    vectors = method_vectors(parsed, embedder)
    dims = {arr.shape[1] for arr in vectors.values()}
    if len(dims) != 1:
        raise MethodFailure("embedding dimension differs between experiments")
    dim = dims.pop()
    info["embedding_dim"] = dim
    if not MIN_DIM <= dim <= MAX_DIM:
        raise MethodFailure(f"embedding dimension {dim} outside [{MIN_DIM}, {MAX_DIM}]")
    for arr in vectors.values():
        if not np.all(np.isfinite(arr)):
            raise MethodFailure("non-finite embedding values")
    results, dump = {}, {}
    for name, exp in experiments.items():
        if exp["kind"] == "sts":
            results[name] = sts_metrics(vectors[name], exp, dump, name)
        else:
            results[name] = classification_metrics(vectors[name], exp, dump, name)
    for name, metrics in results.items():
        for metric, value in metrics.items():
            if not math.isfinite(value):
                raise MethodFailure(f"non-finite {metric} in {name}")
    return results, dump


def write_scores(path: Path, per_method: dict[str, dict], constraints: dict[str, dict]) -> None:
    experiments = {name: {"results": {}} for name in EXPERIMENTS}
    for method, results in per_method.items():
        for name in EXPERIMENTS:
            experiments[name]["results"][method] = results[name]
    payload = {
        "_slice": SLICE,
        "_protocol": "evaluator-run GGUF/hash_bow spec from outputs/<method>/model.json; visible development slice",
        "_constraints": constraints,
        "experiments": experiments,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score methods under outputs/ on the visible development slice.")
    ap.add_argument("--outputs-root", default=str(ROOT / "outputs"))
    ap.add_argument("--output", default=str(ROOT / "scoring" / "scores_train.json"))
    ap.add_argument("methods", nargs="*", help="Optional: only score these method directories (default: all).")
    ap.add_argument("--limit", type=int, default=0, help="Smoke-test mode: use only the first N rows per task.")
    ap.add_argument("--dump-dir", default=None, help="Optional: save per-item predictions for paired analysis.")
    ap.add_argument("--all-failed", default=None, metavar="REASON",
                    help="Write worst values for every method on disk (used when the evaluator itself failed).")
    a = ap.parse_args()

    outputs_root = Path(a.outputs_root)
    methods = discover_methods(outputs_root)
    if a.methods:
        methods = [m for m in methods if m in set(a.methods)]
    methods = methods or ["no_method_found"]
    per_method: dict[str, dict] = {}
    constraints: dict[str, dict] = {}

    if a.all_failed is not None:
        for m in methods:
            per_method[m] = worst_metrics()
            constraints[m] = {"status": "failed", "reason": a.all_failed}
        write_scores(Path(a.output), per_method, constraints)
        return

    experiments = load_experiments(a.limit)
    # Scratch space on the workspace disk, not /tmp: containers may mount a small in-memory /tmp.
    (HERE / ".work").mkdir(exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="emb_eval_train_", dir=HERE / ".work"))
    try:
        embedder = Embedder(experiments, workdir)
        for m in methods:
            info: dict = {}
            try:
                if m == "no_method_found":
                    raise MethodFailure(f"no method directory under {outputs_root}")
                results, dump = evaluate_method(outputs_root / m, experiments, embedder, info)
                info["status"] = "ok"
                if a.dump_dir:
                    Path(a.dump_dir).mkdir(parents=True, exist_ok=True)
                    np.savez(Path(a.dump_dir) / f"{m}.npz", **dump)
            except MethodFailure as exc:
                results = worst_metrics()
                info.update(status="failed", reason=str(exc))
            except Exception as exc:  # noqa: BLE001 - any unexpected error fails this method only
                results = worst_metrics()
                info.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
            per_method[m] = results
            constraints[m] = info
            print(f"[evaluate_train] {m}: {info.get('status')} {info.get('reason', '')}", flush=True)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    write_scores(Path(a.output), per_method, constraints)
    print(json.dumps({m: {e: r for e, r in res.items()} for m, res in per_method.items()}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
