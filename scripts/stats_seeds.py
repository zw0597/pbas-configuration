"""Welch tests, 95% CIs, Holm adjustment and TOST (+/-0.5 pp) from five-seed summaries.
Usage: python scripts/stats_seeds.py data/seeds_summary.csv results/welch_stats.json"""
import csv, json, sys
import numpy as np
from scipy import stats

rows = list(csv.DictReader(open(sys.argv[1])))
margin = 0.5
out = []
for r in rows:
    m1, s1, m2, s2, n = float(r["r18_mean"]), float(r["r18_sd"]), float(r["b3_mean"]), float(r["b3_sd"]), int(r["n_seeds"])
    t, p = stats.ttest_ind_from_stats(m2, s2, n, m1, s1, n, equal_var=False)
    se = np.sqrt(s1**2 / n + s2**2 / n)
    df = se**4 / ((s1**2 / n) ** 2 / (n - 1) + (s2**2 / n) ** 2 / (n - 1))
    d = m2 - m1
    ci95 = (d - stats.t.ppf(.975, df) * se, d + stats.t.ppf(.975, df) * se)
    ci90 = (d - stats.t.ppf(.95, df) * se, d + stats.t.ppf(.95, df) * se)
    p_tost = max(1 - stats.t.cdf((d + margin) / se, df), stats.t.cdf((d - margin) / se, df))
    out.append(dict(dataset=r["dataset"], metric=r["metric"], diff_b3_minus_r18=round(d, 2), welch_t=round(float(t), 3),
                    df=round(float(df), 2), p=float(p), ci95=[round(c, 2) for c in ci95], ci90=[round(c, 2) for c in ci90], tost_p=float(p_tost)))
ps = np.array([o["p"] for o in out]); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
for rank, i in enumerate(order):
    run = max(run, min(1, (m - rank) * ps[i])); adj[i] = run
for o, a in zip(out, adj):
    o["p_holm"] = float(a)
for o in out:
    print(f'{o["dataset"]:9s} {o["metric"]}: diff {o["diff_b3_minus_r18"]:+.2f} CI95 {o["ci95"]} p={o["p"]:.4f} Holm={o["p_holm"]:.3f} TOST={o["tost_p"]:.3f}')
json.dump(out, open(sys.argv[2], "w"), indent=1)
