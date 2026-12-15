# -*- coding: utf-8 -*-
"""Хавсралтын heatmap: WRPC 2024 ба WOLCA 2025-ийн профайл."""
import pickle, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from paths import B
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e"})
fg = pd.read_csv(B + "data/food_groups.csv", encoding="utf-8-sig")
names = fg[fg.include == 1].drop_duplicates("group").set_index("group")["group_name"].to_dict(); names["G32"] = "Гадуур бэлтгэсэн хоол"
d4 = pd.read_csv(B + "data/hh_2024.csv", nrows=2); G = [c[:-4] for c in d4.columns if c.endswith("_cat")]
GN = [names[g] for g in G]
r = json.load(open(B + "out/res5.json"))
cm = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#b7d3f2", "#5b9be3", "#1f5fae", "#0d3a73"])
def hm(th, pi, labels, fn):
    EL = (th * np.arange(th.shape[2])[None, None, :]).sum(-1); K = EL.shape[1]
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * K + 1.2, 7.6))
    im = ax.imshow(EL, aspect="auto", cmap=cm, vmin=0, vmax=3)
    for j in range(EL.shape[0]):
        for k in range(K):
            ax.text(k, j, f"{EL[j,k]:.1f}", ha="center", va="center", fontsize=6.6, color="white" if EL[j, k] > 1.7 else "#1f1f1e")
    ax.set_yticks(range(len(GN))); ax.set_yticklabels(GN, fontsize=7.4)
    ax.set_xticks(range(K)); ax.set_xticklabels([f"{labels[k]}\n{100*pi[k]:.0f}%" for k in range(K)], fontsize=7.2)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 1, 2, 3]).outline.set_visible(False)
    fig.tight_layout(); fig.savefig(B + fn, dpi=200); plt.close(fig)
for key, f, fn in (("wrpc_map", "wrpc2024", "fig/FA_wrpc_heatmap.png"), ("y25_map", "wolca2025", "fig/FA_2025_heatmap.png")):
    fit = pickle.load(open(B + f"out/{f}.pkl", "rb"))
    inv = {v: int(k) for k, v in r[key].items()}
    lab = [f"А{inv[k]+1}~" if k in inv else "–" for k in range(fit["K"])]
    lab = [f"{k+1}\n({lab[k]})" for k in range(fit["K"])]
    hm(fit["theta"].mean(0), fit["pi"].mean(0), lab, fn)
print("ok")
