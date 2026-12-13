#!/usr/bin/env python3
"""Plot the Pearson-distance clustermap from the log2 RUVg output."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import zscore

parser = argparse.ArgumentParser()
parser.add_argument("corrected_csv", type=Path, help="RUVg normalized counts on the log2(count + 1) scale")
parser.add_argument("output", type=Path, help="Output PNG path")
args = parser.parse_args()

gene_palette = {"QKI": "#D47BA4", "PTBP1": "#D55E00", "ILF2": "#F0E442",
                "RBFOX2": "#009E73", "HNRNPU": "#0072B2", "SRSF3": "#56B4E9"}
expr = pd.read_csv(args.corrected_csv, index_col=0).drop(columns="symbol", errors="ignore")
if expr.shape[1] != 32 or expr.columns.duplicated().any():
    raise ValueError("Expected 32 uniquely named samples.")

sd = expr.std(axis=1)
top20 = sd.index[(sd >= sd.quantile(.8)) & (sd > 0)]
sub = expr.loc[top20].copy()
sub.columns = [f"{c.rsplit('_r', 1)[1]}_{c.rsplit('_r', 1)[0]}" for c in sub.columns]
sub = sub[[c for c in sub.columns if not c.split('_', 1)[1].startswith(('siLUC1', 'Control'))]]
if sub.shape[1] != 24:
    raise ValueError("Expected 24 KD samples after excluding controls.")

zs = pd.DataFrame(zscore(sub.T.values, axis=1), index=sub.columns, columns=sub.index)
distances = pdist(zs.values, metric="correlation")
lk = linkage(distances, method="average")
dm = pd.DataFrame(squareform(distances), index=sub.columns, columns=sub.columns)
conditions = dm.columns.str.replace(r"^\d+_", "", regex=True)
palette = {x: gene_palette.get(x.removesuffix("_chx").removeprefix("si"), "#CCCCCC")
           for x in conditions.unique()}
replicates = dm.columns.str.split('_').str[0]
colors = pd.DataFrame({
    "Experiment": [palette[x] for x in conditions],
    "CHX": ["#D05F5D" if x.endswith("_chx") else "#9ECAE1" for x in conditions],
    "Replicate": [{"1": "#9370DB", "2": "#E6AB02"}[x] for x in replicates],
}, index=dm.columns)

g = sns.clustermap(dm, row_linkage=lk, col_linkage=lk, row_colors=colors, col_colors=colors,
                   cmap="vlag_r", figsize=(10, 10), xticklabels=True, yticklabels=True,
                   cbar_kws={"label": "distance"})
g.ax_heatmap.yaxis.tick_left()
g.ax_heatmap.tick_params(axis="y", labelleft=True, labelright=False, length=0, pad=60)
g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), rotation=0, fontsize=9)
for label in g.ax_heatmap.get_yticklabels():
    label.set_color(palette.get(label.get_text().split("_", 1)[1], "#000000"))
pos = g.ax_row_dendrogram.get_position()
g.ax_row_dendrogram.set_position([pos.x0 - .1, pos.y0, pos.width, pos.height])
g.fig.suptitle(f"1 - Pearson r | top-20% variable genes: {len(top20):,} | RUVg k=1", y=1.02)
args.output.parent.mkdir(parents=True, exist_ok=True)
g.fig.savefig(args.output, dpi=200, bbox_inches="tight")
print(f"Genes: {len(top20):,}; input samples: {expr.shape[1]}; KD samples: {sub.shape[1]}")
print(f"Saved: {args.output}")
