"""Per-category Wilcoxon signed-rank tests (15 MVTec AD categories as paired units).
Usage: python scripts/stats_percategory.py data/percategory_iauroc_mvtec.csv results/wilcoxon_percategory.json"""
import csv, json, sys
import numpy as np
from scipy import stats

rows = list(csv.DictReader(open(sys.argv[1])))
cols = [c for c in rows[0] if c != "category"]
X = {c: np.array([float(r[c]) for r in rows]) for c in cols}
out = {}
for ours in ["Ours_R18", "Ours_B3"]:
    for base in cols:
        if base == ours: continue
        d = X[ours] - X[base]
        if np.all(d == 0): continue
        res = stats.wilcoxon(X[ours], X[base], zero_method="wilcox")
        out[f"{ours}_vs_{base}"] = dict(mean_diff=round(float(d.mean()), 2), p=round(float(res.pvalue), 4), n_nonzero=int((d != 0).sum()))
        print(f"{ours} vs {base:15s} mean diff {d.mean():+.2f}  p={res.pvalue:.3f}")
json.dump(out, open(sys.argv[2], "w"), indent=1)
