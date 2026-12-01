"""Figures for the MVA revision of paper 69. All numbers are taken verbatim from the
ASOC manuscript / EIC conference tables (single runs, seed 0) and the five-seed
summary; nothing is simulated."""
import sys, json, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.linewidth": 0.7,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
C = {"R18": "#1f6fb4", "B3": "#d1495b", "WRN50": "#2a9d8f", "R34": "#7a7a7a", "B1": "#b08900", "MN": "#8e6cc0", "PBAS": "#222222"}

# name, key, params(M), FPS, I, P, GMACs(backbone truncated + head, 1-layer proj, see macs.json)
BB = [("WideResNet-50", "WRN50", 68.88, 106, 99.5, 98.3),
      ("ResNet-18", "R18", 11.69, 246, 98.5, 97.4),
      ("ResNet-34", "R34", 21.80, 148, 98.4, 97.6),
      ("MnasNet-A1", "MN", 3.89, 97, 66.9, 77.5),
      ("EfficientNet-B1", "B1", 7.79, 62, 95.1, 92.7),
      ("EfficientNet-B3", "B3", 12.23, 52, 99.1, 96.6)]
SEED = {"R18": (97.91, 0.62), "B3": (99.14, 0.11)}


def dominated(a, b):  # is a dominated by b ? objectives: I max, P max, FPS max, params min
    ge = [b[4] >= a[4], b[5] >= a[5], b[3] >= a[3], b[2] <= a[2]]
    gt = [b[4] > a[4], b[5] > a[5], b[3] > a[3], b[2] < a[2]]
    return all(ge) and any(gt)


nd_full = [a[0] for a in BB if not any(dominated(a, b) for b in BB if b is not a)]


def dom_img(a, b):  # image-level plane only: I max, params min, FPS max
    ge = [b[4] >= a[4], b[3] >= a[3], b[2] <= a[2]]; gt = [b[4] > a[4], b[3] > a[3], b[2] < a[2]]
    return all(ge) and any(gt)


nd_img = [a[0] for a in BB if not any(dom_img(a, b) for b in BB if b is not a)]
json.dump({"nondominated_I_P_FPS_params": nd_full, "nondominated_I_FPS_params": nd_img}, open(OUT + "/pareto_sets.json", "w"), indent=1)
print("ND (I,P,FPS,params):", nd_full); print("ND (I,FPS,params):", nd_img)

# ---------- Fig: accuracy vs params and vs FPS (two panels) ----------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
OFF = {0: {"WRN50": (-58, -12), "R18": (-44, -4), "R34": (4, -11), "B1": (5, -3), "B3": (5, 5)},
       1: {"WRN50": (6, -12), "R18": (-30, 8), "R34": (-20, -12), "B1": (5, -3), "B3": (-8, -13)}}
for pi, (ax, xi, xl) in enumerate([(axs[0], 2, "Backbone parameters (M, architecture-level)"), (axs[1], 3, "Throughput on RTX 3090 (FPS, batch 1)")]):
    for n, k, p, f, i, pa in BB:
        x = [p, f][xi - 2]
        if k == "MN":
            ax.annotate("MnasNet-A1\n(66.9, off scale)", xy=(x, 90.3), xytext=(x + (2 if xi == 2 else 0), 91.9), ha="left" if xi == 2 else "center", fontsize=6.8, color=C[k],
                        arrowprops=dict(arrowstyle="->", color=C[k], lw=0.8))
            continue
        ax.scatter(x, i, s=36, color=C[k], zorder=3, edgecolor="white", linewidth=0.6)
        if k in SEED:
            m, sd = SEED[k]
            ax.errorbar(x, m, yerr=sd, fmt="D", ms=3.5, color=C[k], mfc="white", capsize=2, lw=0.9, zorder=4)
        ax.annotate(n, (x, i), xytext=OFF[pi][k], textcoords="offset points", fontsize=7.2, color=C[k])
    xpb = 68.88 if xi == 2 else 75
    ax.scatter(xpb, 99.8, marker="*", s=80, color=C["PBAS"], zorder=5)
    ax.annotate("PBAS published\n(WRN-50, 400 ep.)", (xpb, 99.8), xytext=(-70, -4) if xi == 2 else (9, 1), textcoords="offset points", fontsize=6.8)
    ax.set_xlabel(xl); ax.set_ylabel("Image-level AUROC (%)")
    ax.set_ylim(90, 101.4); ax.grid(alpha=0.25, lw=0.5)
axs[0].set_xlim(0, 75); axs[1].set_xlim(30, 265)
axs[0].set_title("(a) accuracy vs. size", fontsize=8.5, loc="left"); axs[1].set_title("(b) accuracy vs. throughput", fontsize=8.5, loc="left")
fig.tight_layout(); fig.savefig(OUT + "/fig_tradeoff.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Fig: layer ablation 10 -> 100 epochs ----------
L = [("Blocks.6 only\n(\"Blocks\")", 95.6, 92.6, 96.1, 96.4), ("B1+B2", 86.0, 85.2, 93.1, 94.1), ("B2+B3", 94.0, 94.8, 96.3, 95.3),
     ("B5+B6", 95.3, 95.0, 98.5, 95.2), ("B4+B5+B6", 96.4, 95.2, 98.4, 95.4), ("B3+B4+B5+B6", 96.7, 95.4, 98.5, 96.1),
     ("B2+...+B6", 96.3, 95.6, 98.9, 96.3), ("B3×2+B4+B5+B6", 97.3, 96.1, 99.1, 96.6)]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
x = np.arange(len(L))
for ax, j, lab in [(axs[0], 1, "I-AUROC (%)"), (axs[1], 2, "P-AUROC (%)")]:
    v10 = [r[j] for r in L]; v100 = [r[j + 2] for r in L]
    ax.bar(x - 0.2, v10, 0.38, color="#9fb7d3", label="10-epoch screen")
    ax.bar(x + 0.2, v100, 0.38, color="#1f4e79", label="100-epoch training")
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in L], rotation=40, ha="right", fontsize=6.6)
    ax.set_ylim(84, 100.5); ax.set_ylabel(lab); ax.grid(axis="y", alpha=0.25, lw=0.5)
axs[0].legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(OUT + "/fig_layers.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Fig: five-seed results on three datasets ----------
S = {"MVTec AD": {"I": ((97.91, .62), (99.14, .11)), "P": ((96.88, .34), (96.83, .06))},
     "VisA": {"I": ((93.96, .75), (94.96, .16)), "P": ((97.33, .16), (97.05, .13))},
     "MPDD": {"I": ((93.81, .94), (96.93, .83)), "P": ((96.76, .99), (97.20, .31))}}
PB = {"MVTec AD": (99.8, 98.6), "VisA": (97.7, 98.6), "MPDD": (97.7, 98.8)}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
for ax, m, lab in [(axs[0], "I", "I-AUROC (%)"), (axs[1], "P", "P-AUROC (%)")]:
    for k, ds in enumerate(S):
        (a, sa), (b, sb) = S[ds][m]
        ax.errorbar(k - 0.12, a, yerr=sa, fmt="o", color=C["R18"], capsize=2.5, label="ResNet-18" if k == 0 else None)
        ax.errorbar(k + 0.12, b, yerr=sb, fmt="s", color=C["B3"], capsize=2.5, label="EfficientNet-B3" if k == 0 else None)
        ax.scatter(k, PB[ds][0 if m == "I" else 1], marker="*", s=55, color="k", label="PBAS (published)" if k == 0 else None, zorder=5)
    ax.set_xticks(range(3)); ax.set_xticklabels(list(S)); ax.set_ylabel(lab); ax.set_xlim(-0.5, 2.5); ax.grid(axis="y", alpha=0.25, lw=0.5)
axs[0].legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(OUT + "/fig_seeds.pdf", bbox_inches="tight"); plt.close(fig)
print("ok")
