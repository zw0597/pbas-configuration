"""Idealised scoring-grid model (no learned model, no dataset).

A square defect of side s pixels is placed at a random position in a 288x288 image.
An *oracle* patch scorer outputs, for each cell of a grid with stride g, the fraction
of the cell covered by the defect (i.e. a perfect patch-level detector). The cell
scores are upsampled bilinearly to 288x288 and smoothed with a Gaussian (sigma=4),
exactly as in the PBAS post-processing. Pixel AUROC and pixel AP are computed over
N anomalous images plus N normal images (all-zero maps). Any loss is therefore due
only to the scoring stride and the post-processing, not to feature quality.
"""
import json, sys
import numpy as np
import torch, torch.nn.functional as F
from scipy import ndimage
from sklearn.metrics import roc_auc_score, average_precision_score

H = 288; SIGMA = 4; N = 60
rng = np.random.default_rng(0)
out = {}
for s in [8, 16, 32, 64]:
    for g in [8, 16, 32]:
        maps, gts = [], []
        for k in range(N):
            gt = np.zeros((H, H), np.float32)
            y, x = rng.integers(0, H - s, 2)
            gt[y:y + s, x:x + s] = 1
            n = H // g
            cell = gt.reshape(n, g, n, g).mean(axis=(1, 3))
            # small score noise so that normal pixels are not all tied at exactly zero
            cell = cell + rng.normal(0, 0.02, cell.shape)
            up = F.interpolate(torch.from_numpy(cell)[None, None].float(), size=(H, H), mode="bilinear", align_corners=False)[0, 0].numpy()
            m = ndimage.gaussian_filter(up, SIGMA)
            maps.append(m); gts.append(gt)
            zn = rng.normal(0, 0.02, (n, n))
            upn = F.interpolate(torch.from_numpy(zn)[None, None].float(), size=(H, H), mode="bilinear", align_corners=False)[0, 0].numpy()
            maps.append(ndimage.gaussian_filter(upn, SIGMA)); gts.append(np.zeros((H, H), np.float32))
        yv = np.concatenate([g_.ravel() for g_ in gts]); sv = np.concatenate([m.ravel() for m in maps])
        # subsample normal pixels for speed (keep all defect pixels)
        idx_pos = np.where(yv == 1)[0]; idx_neg = np.where(yv == 0)[0]
        idx_neg = rng.choice(idx_neg, size=min(len(idx_neg), 400000), replace=False)
        w_neg = (yv == 0).sum() / len(idx_neg)
        idx = np.concatenate([idx_pos, idx_neg]); wt = np.concatenate([np.ones(len(idx_pos)), np.full(len(idx_neg), w_neg)])
        au = roc_auc_score(yv[idx], sv[idx], sample_weight=wt); ap = average_precision_score(yv[idx], sv[idx], sample_weight=wt)
        out[f"s{s}_g{g}"] = dict(defect_px=s, stride=g, P_AUROC=round(100 * au, 2), P_AP=round(100 * ap, 2))
        print(out[f"s{s}_g{g}"], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
