# pbas-configuration

Analysis code and data for the paper

> **Feature hierarchy, scoring stride and backbone family in feature-space anomaly synthesis: a controlled analysis of detection, localization and cost**
> Zhongcai Zhang, Qinghui Wang, Jinkai Lan, Xuewu Liu, Ziyang Chen, Wei Zeng (Longyan University). Manuscript under review.

The study keeps the official [PBAS](https://github.com/cqylunlun/PBAS) implementation (Chen et al., IEEE TCSVT 2025) fixed and varies only the backbone, the backbone stages that are read and the embedding width. This repository contains everything needed to reproduce the analyses in the paper that do not require GPU training: the cost profile, the statistical tests, the stage-ranking agreement, the idealized scoring-stride model and the figures.

## Contents

| Path | What it is |
|---|---|
| `data/backbones_mvtec.csv` | Six backbones on MVTec AD (100 epochs): stages, parameters, patch grid, FPS, single-run and five-seed I-/P-AUROC; published PBAS for reference |
| `data/layers_effnetb3.csv` | 18 EfficientNet-B3 stage sets, 10-epoch screen and (8 sets) 100-epoch training |
| `data/seeds_summary.csv` | Five-seed mean and SD for ResNet-18 and EfficientNet-B3 on MVTec AD, VisA, MPDD |
| `data/percategory_iauroc_mvtec.csv` | Per-category I-AUROC of our two configurations and published baselines (sources: see paper, Table 4) |
| `scripts/macs_only.py` | MAC counts (fvcore): backbone executed vs. truncated at the deepest stage read, head on all patches |
| `scripts/profile_pbas.py` | Re-implementation of the PBAS inference graph for MAC counting and latency timing (CPU / Apple MPS); imports `common.py`/`model.py` from official PBAS |
| `scripts/stats_seeds.py` | Welch tests, 95% CIs, Holm adjustment, TOST (±0.5 pp) |
| `scripts/stats_percategory.py` | Wilcoxon signed-rank tests over the 15 MVTec AD categories |
| `scripts/layer_rank.py` | Spearman / Kendall agreement between 10-epoch and 100-epoch stage rankings |
| `scripts/stride_sim.py`, `scripts/plot_stride.py` | Idealized oracle model: pixel AUROC / AP vs. scoring stride and defect size (no learned model, no dataset); Fig. 4 |
| `scripts/make_figs.py` | Figures 2, 3 and 5 of the paper |
| `results/` | Outputs of the scripts above |
| `figures/` | Figure PDFs |
| `runs/` | Training configurations and per-seed, per-category logs (see `runs/README.md`) |

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
bash third_party/fetch_pbas.sh            # downloads common.py / model.py of official PBAS (MIT) at a pinned commit

python scripts/stats_seeds.py      data/seeds_summary.csv              results/welch_stats.json
python scripts/stats_percategory.py data/percategory_iauroc_mvtec.csv  results/wilcoxon_percategory.json
python scripts/layer_rank.py       data/layers_effnetb3.csv            results/layer_rank.json
python scripts/stride_sim.py       results/stride_sim.json
python scripts/plot_stride.py      results/stride_sim.json figures/fig_stride.pdf
python scripts/macs_only.py        results/macs.json                   # needs third_party/pbas
python scripts/make_figs.py        figures
```

MAC counts are independent of hardware. The embedding widths D used in `profile_pbas.py` (384 for ResNet-18/34, 896 for EfficientNet/MnasNet, 1536 for WideResNet-50) determine the head cost; see the paper, Table 8.

## Training runs

All detectors were trained with the official PBAS code (`main.py`) on one NVIDIA RTX 3090, changing only `-b`, `-le`, `--pretrain_embed_dimension`, `--target_embed_dimension` and `--meta_epochs 100` (10 for screening); the checkpoint rule is the official one (best I-AUROC + P-AUROC per category). Datasets: [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), [VisA](https://github.com/amazon-science/spot-diff), [MPDD](https://github.com/stepanje/MPDD).

## License

MIT for the code in this repository (see `LICENSE`). PBAS modules fetched into `third_party/` remain under their own MIT license (© 2024 Qiyu Chen).
