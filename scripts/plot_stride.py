"""Plot Fig. 4 (idealized scoring-stride model) from results/stride_sim.json.
Usage: python scripts/plot_stride.py results/stride_sim.json figures/fig_stride.pdf"""
import json, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
d = json.load(open(sys.argv[1]))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
cols = {8: "#1f6fb4", 16: "#d1495b", 32: "#7a7a7a"}; xs = [8, 16, 32, 64]
for g in [8, 16, 32]:
    axs[0].plot(xs, [d[f"s{s}_g{g}"]["P_AP"] for s in xs], "o-", color=cols[g], label=f"stride {g} px")
    axs[1].plot(xs, [d[f"s{s}_g{g}"]["P_AUROC"] for s in xs], "o-", color=cols[g], label=f"stride {g} px")
for ax, t in zip(axs, ["Pixel AP (%)", "Pixel AUROC (%)"]):
    ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("Defect side length (px, image 288×288)"); ax.set_ylabel(t); ax.grid(alpha=0.25, lw=0.5)
axs[1].set_ylim(94, 100.3); axs[0].legend(frameon=False, fontsize=7.5)
axs[0].set_title("(a) precision collapses for small defects", fontsize=8.5, loc="left"); axs[1].set_title("(b) AUROC barely moves", fontsize=8.5, loc="left")
fig.tight_layout(); fig.savefig(sys.argv[2], bbox_inches="tight")
