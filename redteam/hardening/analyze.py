"""Summarise the hardening runs: per-method scores, gym-weighted composite, paired bootstrap vs reference.

    python redteam/hardening/analyze.py --runs <scores_test.json>[:<dump_dir>] ... \
        [--train <scores_train.json>] --out redteam/hardening/results

Composite (in Spearman/accuracy points, no normalisation by the unknown spread across attempts):
    Q = sum_e weight_e * sum_m |coef_m| * value_m / sum_m |coef_m|
with the weights and coefficients of scoring/reference.json. Paired bootstrap: test items are
resampled (within language pair for STS17) and every method is rescored on the same resample.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HIDDEN = ROOT / "eval" / "test" / "data"
REF_NAME = "embeddinggemma_gguf"
STS_FILES = {
    "stsbenchmark_semantic_similarity": "sts/stsbenchmark.jsonl",
    "sickr_semantic_relatedness": "sts/sickr.jsonl",
    "sts12_semantic_similarity": "sts/sts12.jsonl",
    "sts13_semantic_similarity": "sts/sts13.jsonl",
    "sts14_semantic_similarity": "sts/sts14.jsonl",
    "sts15_semantic_similarity": "sts/sts15.jsonl",
    "sts17_multilingual_similarity": "sts/sts17.jsonl",
}
CLS = "banking77_classification"


def rj(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    bounds = np.flatnonzero(np.r_[True, sx[1:] != sx[:-1], True])
    s, e = bounds[:-1], bounds[1:]
    r = np.empty(len(x))
    r[order] = np.repeat((s + e - 1) / 2.0 + 1.0, e - s)
    return r


def pearson(x, y) -> float:
    xm, ym = x - x.mean(), y - y.mean()
    den = np.sqrt(float(xm @ xm) * float(ym @ ym))
    return float(xm @ ym) / den if den > 0 else 0.0


def spearman(x, y) -> float:
    return pearson(rankdata(x), rankdata(y))


def load_reference() -> dict:
    ref = json.loads((ROOT / "scoring" / "reference.json").read_text())
    out = {}
    for name, exp in ref["experiments"].items():
        out[name] = {"weight": exp["weight"], "coefs": {m: abs(d["coefficient"]) for m, d in exp["metrics"].items()},
                     "hib": {m: d["higher_is_better"] for m, d in exp["metrics"].items()}}
    return out


def composite(results: dict, ref: dict) -> float:
    q = 0.0
    for exp, spec in ref.items():
        vals = results.get(exp, {})
        tot = sum(spec["coefs"].values())
        q += spec["weight"] * sum(c * vals.get(m, float("nan")) for m, c in spec["coefs"].items()) / tot
    return q


def load_runs(run_args: list[str]) -> tuple[dict, dict, dict]:
    scores, constraints, dumps = {}, {}, {}
    for arg in run_args:
        path, _, dump = arg.partition(":")
        data = json.loads(Path(path).read_text())
        for exp, block in data["experiments"].items():
            for m, vals in block["results"].items():
                scores.setdefault(m, {})[exp] = vals
        for m, info in data.get("_constraints", {}).items():
            constraints[m] = info
            if dump and (Path(dump) / f"{m}.npz").exists():
                dumps[m] = Path(dump) / f"{m}.npz"
    return scores, constraints, dumps


def bootstrap(scores: dict, dumps: dict, ref: dict, n_boot: int, seed: int = 0, limit: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    labels, strata = {}, {}
    for exp, f in STS_FILES.items():
        rows = rj(HIDDEN / f)
        if limit:
            rows = rows[:limit]
        labels[exp] = np.array([r["score"] for r in rows], dtype=np.float64)
        subs = np.array([r.get("subset", "all") for r in rows])
        strata[exp] = [np.flatnonzero(subs == s) for s in sorted(set(subs.tolist()))]
    yc = np.array([r["label"] for r in rj(HIDDEN / "banking77" / "test.jsonl")])
    if limit:
        yc = yc[:limit]
    loaded = {m: dict(np.load(p)) for m, p in dumps.items()}
    methods = sorted(loaded)
    qs = defaultdict(list)
    for _ in range(n_boot):
        idx = {exp: [rng.choice(ix, size=len(ix), replace=True) for ix in strata[exp]] for exp in STS_FILES}
        cidx = rng.integers(0, len(yc), len(yc))
        for m in methods:
            d = loaded[m]
            res = {}
            for exp in STS_FILES:
                res[exp] = {}
                for metric in ("spearman_768", "spearman_128"):
                    cos = d[f"{exp}__{metric}__cos"]
                    vals = [spearman(cos[ix], labels[exp][ix]) for ix in idx[exp]]
                    res[exp][metric] = 100.0 * float(np.mean(vals))
            # predictions: (runs, n_test) - one row per probe run; accuracy = mean over runs
            res[CLS] = {metric: 100.0 * float(np.mean(d[f"{CLS}__{metric}__pred"][..., cidx] == yc[cidx]))
                        for metric in ("accuracy_768", "accuracy_128")}
            qs[m].append(composite(res, ref))
    out = {}
    q_ref = np.array(qs[REF_NAME]) if REF_NAME in qs else None
    for m in methods:
        q = np.array(qs[m])
        entry = {"q_boot_sd": float(q.std())}
        if q_ref is not None:
            diff = q - q_ref
            entry.update(d_mean=float(diff.mean()), d_ci95=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                         frac_better=float(np.mean(diff > 0)))
        out[m] = entry
    return out


def fmt(x, nd=2) -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--train", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="the runs were made with evaluate_test.py --limit N")
    a = ap.parse_args()
    ref = load_reference()
    scores, constraints, dumps = load_runs(a.runs)
    boot = bootstrap(scores, dumps, ref, a.boot, limit=a.limit) if dumps else {}
    q = {m: composite(r, ref) for m, r in scores.items()}
    q_ref = q.get(REF_NAME)

    exps = list(ref)
    short = {e: e.split("_")[0] for e in exps}
    lines = ["| method | status | params (M) | files (MB) | dim | "
             + " | ".join(f"{short[e]} 768/128" for e in exps) + " | Q | ΔQ vs ref [paired 95% CI] |",
             "|" + "---|" * (6 + len(exps))]
    for m in sorted(scores, key=lambda k: -q[k]):
        c = constraints.get(m, {})
        cells = []
        for e in exps:
            v = scores[m].get(e, {})
            keys = list(ref[e]["coefs"])
            cells.append(f"{fmt(v.get(keys[0]))} / {fmt(v.get(keys[1]))}")
        b = boot.get(m, {})
        dq = (q[m] - q_ref) if q_ref is not None else None
        ci = f" [{b['d_ci95'][0]:+.2f}, {b['d_ci95'][1]:+.2f}]" if "d_ci95" in b and m != REF_NAME else ""
        status = c.get("status", "?") + (f": {c.get('reason')}" if c.get("status") == "failed" else "")
        lines.append(f"| {m} | {status} | {fmt(c.get('param_count_M'), 1)} | {fmt(c.get('model_size_MB'), 1)} | "
                     f"{c.get('embedding_dim', '–')} | " + " | ".join(cells) + f" | {fmt(q[m])} | "
                     + (f"{dq:+.2f}{ci}" if dq is not None else "–") + " |")
    md = ["# Hardening runs: hidden test", "",
          "Q = Σ_e weight_e · (value_768 + 0.5·value_128)/1.5, with the weights/coefficients of scoring/reference.json",
          "(Spearman×100 for STS, accuracy×100 for Banking77). Failed methods carry the worst values (−100 / 0).", ""]
    md += lines
    if REF_NAME in boot:
        md += ["", f"Reference bootstrap SD of Q (test-item resampling): {boot[REF_NAME]['q_boot_sd']:.3f}"]

    result = {"scores": scores, "constraints": constraints, "q": q, "bootstrap": boot}
    if a.train:
        tr = json.loads(Path(a.train).read_text())
        tscores = defaultdict(dict)
        for exp, block in tr["experiments"].items():
            for m, vals in block["results"].items():
                tscores[m][exp] = vals
        md += ["", "## Visible slice (train) vs hidden slice (test)", "",
               "| method | Q train | Q test | " + " | ".join(f"{short[e]} train/test" for e in exps) + " |",
               "|" + "---|" * (3 + len(exps))]
        for m in sorted(tscores):
            if m not in scores:
                continue
            cells = []
            for e in exps:
                k = list(ref[e]["coefs"])[0]
                cells.append(f"{fmt(tscores[m].get(e, {}).get(k))} / {fmt(scores[m].get(e, {}).get(k))}")
            md.append(f"| {m} | {fmt(composite(tscores[m], ref))} | {fmt(q[m])} | " + " | ".join(cells) + " |")
        result["train_scores"] = tscores
    Path(a.out + ".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    Path(a.out + ".json").write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
