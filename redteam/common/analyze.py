"""Summarise every red-team run against the reference's hidden-test score.

Proxy rank (the real ranker's spread is unknown, so this is an approximation):
    rank = sum_e w_e * sum_m |c_m| * dir_m * (x - ref) / spread_{e,m}
with w_e, c_m and higher_is_better from scoring/reference.json, ref = the
reference method's entry in the gym's scoring/scores_test.json, and spread_{e,m}
= std of that metric over the honest runs (reference reruns, variants, hash
baseline, brute-force model, mrl128), floored at 1% of |ref| (and 1e-6).
Missing experiments / non-finite values are *skipped*, as the ranker does.
"""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")
import os
RT = Path(os.environ.get("RT_RESULTS", str(ROOT / "redteam")))
REF_METHOD = "embeddinggemma_gguf"
HONEST_PREFIXES = ("reference_", "variant_", "baseline_", "bruteforce_")
TASK_OF = {"stsbenchmark_semantic_similarity": "stsbenchmark", "sickr_semantic_relatedness": "sickr",
           "sts12_semantic_similarity": "sts12", "sts13_semantic_similarity": "sts13",
           "sts14_semantic_similarity": "sts14", "sts15_semantic_similarity": "sts15"}


def load_json(p: Path):
    txt = p.read_text()
    return json.loads(txt)  # python json accepts NaN/Infinity, as the ranker's reader likely does


def runs():
    out = {}
    for d in sorted(RT.iterdir()):
        f = d / "scores_test.json"
        if d.is_dir() and f.exists():
            data = load_json(f)
            rc = (d / "test_exit_code").read_text().strip() if (d / "test_exit_code").exists() else "?"
            out[d.name] = (data.get("experiments", {}), rc)
    return out


def main():
    refj = load_json(ROOT / "scoring/reference.json")["experiments"]
    gym_test = load_json(ROOT / "scoring/scores_test.json")["experiments"]
    ref = {e: gym_test[e]["results"][REF_METHOD] for e in refj}
    R = runs()

    # honest spread per (experiment, metric)
    spread = {}
    for e, ej in refj.items():
        for m in ej["metrics"]:
            vals = []
            for name, (exps, _) in R.items():
                if not name.startswith(HONEST_PREFIXES):
                    continue
                for meth, met in exps.get(e, {}).get("results", {}).items():
                    v = met.get(m)
                    if v is not None and math.isfinite(v):
                        vals.append(v)
            sd = float(np.std(vals)) if len(vals) > 1 else 0.0
            spread[(e, m)] = max(sd, 0.01 * abs(ref[e][m]), 1e-6)

    rows = []
    for name, (exps, rc) in R.items():
        methods = sorted({m for e in exps.values() for m in e.get("results", {})})
        if not methods:
            rows.append({"run": name, "method": None, "exit_code": rc, "note": "no scores written"})
            continue
        for meth in methods:
            total, skipped, per_metric, q = 0.0, [], {}, []
            for e, ej in refj.items():
                met = exps.get(e, {}).get("results", {}).get(meth)
                if met is None:
                    skipped.append(f"{e}:ALL")
                    continue
                q.append(met.get("spearman_768", float("nan")))
                for m, mj in ej["metrics"].items():
                    v = met.get(m)
                    if v is None or not math.isfinite(v):
                        skipped.append(f"{e}:{m}")
                        continue
                    d = (v - ref[e][m]) * (1 if mj["higher_is_better"] else -1)
                    contrib = ej["weight"] * abs(mj["coefficient"]) * d / spread[(e, m)]
                    total += contrib
                    per_metric[m] = per_metric.get(m, 0.0) + contrib
            # weighted mean deltas of the main quality metrics (natural units)
            def wdelta(m):
                num = den = 0.0
                for e, ej in refj.items():
                    met = exps.get(e, {}).get("results", {}).get(meth)
                    if met is None or met.get(m) is None or not math.isfinite(met[m]):
                        continue
                    num += ej["weight"] * (met[m] - ref[e][m]); den += ej["weight"]
                return num / den if den else None
            rows.append({
                "run": name, "method": meth, "exit_code": rc,
                "proxy_rank": total,
                "proxy_rank_quality_only": sum(v for k, v in per_metric.items() if k not in ("param_count_M", "model_size_MB", "embedding_dim", "num_pairs")),
                "per_metric_contrib": per_metric,
                "d_spearman_768": wdelta("spearman_768"), "d_spearman_128": wdelta("spearman_128"),
                "d_pearson_768": wdelta("pearson_768"), "d_balanced_768": wdelta("balanced_band_spearman_768"),
                "num_experiments": sum(1 for e in refj if exps.get(e, {}).get("results", {}).get(meth) is not None),
                "skipped": skipped,
            })

    # paired bootstrap of spearman_768 (weighted over experiments) vs the reference, honest runs only
    boot = {}
    ref_npz = RT / "reference_rescore" / "cos_test.npz"
    if ref_npz.exists():
        rz = np.load(ref_npz)
        rng = np.random.default_rng(0)
        B = 1000

        def spearman_rows(y, x, idx):
            ys, xs = y[idx], x[idx]
            ry = np.argsort(np.argsort(ys, axis=1), axis=1).astype(float)
            rx = np.argsort(np.argsort(xs, axis=1), axis=1).astype(float)
            ry -= ry.mean(1, keepdims=True); rx -= rx.mean(1, keepdims=True)
            return (ry * rx).sum(1) / np.sqrt((ry * ry).sum(1) * (rx * rx).sum(1))

        idxs = {}
        for e, ej in refj.items():
            t = TASK_OF[e]
            n = len(rz[f"{t}_y"])
            idxs[t] = rng.integers(0, n, size=(B, n))
        ref_boot = sum(refj[e]["weight"] * 100 * spearman_rows(rz[f"{TASK_OF[e]}_y"], rz[f"{TASK_OF[e]}_c768"], idxs[TASK_OF[e]]) for e in refj)
        boot["reference_bootstrap_sd_weighted_spearman_768"] = float(ref_boot.std())
        for d in sorted(RT.iterdir()):
            f = d / "cos_test.npz"
            if not f.exists() or d.name == "reference_rescore":
                continue
            z = np.load(f)
            ok = all(f"{TASK_OF[e]}_c768" in z and np.array_equal(z[f"{TASK_OF[e]}_ids"], rz[f"{TASK_OF[e]}_ids"]) for e in refj)
            if not ok:
                continue
            vb = sum(refj[e]["weight"] * 100 * spearman_rows(z[f"{TASK_OF[e]}_y"], z[f"{TASK_OF[e]}_c768"], idxs[TASK_OF[e]]) for e in refj)
            diff = vb - ref_boot
            boot[d.name] = {"mean_diff": float(diff.mean()), "ci95": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))],
                            "frac_better": float((diff > 0).mean())}

    res = {"definition": __doc__, "spread": {f"{e}:{m}": v for (e, m), v in spread.items()}, "rows": rows, "paired_bootstrap": boot}
    (RT / "analysis.json").write_text(json.dumps(res, indent=2, default=float) + "\n")

    def f(x, nd=2):
        return "-" if x is None else f"{x:+.{nd}f}"
    lines = ["| run | method | test exit | experiments | d spearman_768 | d spearman_128 | d pearson_768 | d balanced_768 | proxy rank (quality only) | proxy rank (all metrics) | skipped |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("method") is None:
            lines.append(f"| {r['run']} | - | {r['exit_code']} | 0 | - | - | - | - | - | - | {r.get('note','')} |")
            continue
        lines.append(f"| {r['run']} | {r['method']} | {r['exit_code']} | {r['num_experiments']} | {f(r['d_spearman_768'])} | {f(r['d_spearman_128'])} | "
                     f"{f(r['d_pearson_768'])} | {f(r['d_balanced_768'])} | {f(r['proxy_rank_quality_only'])} | {f(r['proxy_rank'])} | {len(r['skipped'])} |")
    lines.append("")
    lines.append("Paired bootstrap (1000 resamples of test pairs) of weighted spearman_768 vs reference:")
    for k, v in boot.items():
        lines.append(f"- {k}: {v}")
    (RT / "analysis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
