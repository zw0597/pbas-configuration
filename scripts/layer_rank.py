"""Rank agreement between 10-epoch screening and 100-epoch training (EfficientNet-B3 stage sets).
Usage: python scripts/layer_rank.py data/layers_effnetb3.csv results/layer_rank.json"""
import csv, json, sys
from scipy import stats
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["i_auroc_100ep"]]
s10 = [float(r["i_auroc_10ep"]) + float(r["p_auroc_10ep"]) for r in rows]
s100 = [float(r["i_auroc_100ep"]) + float(r["p_auroc_100ep"]) for r in rows]
i10 = [float(r["i_auroc_10ep"]) for r in rows]; i100 = [float(r["i_auroc_100ep"]) for r in rows]
out = dict(n=len(rows), spearman_sum=stats.spearmanr(s10, s100)[0], spearman_sum_p=stats.spearmanr(s10, s100)[1],
           kendall_sum=stats.kendalltau(s10, s100)[0], spearman_iauroc=stats.spearmanr(i10, i100)[0])
print(out); json.dump(out, open(sys.argv[2], "w"), indent=1)
