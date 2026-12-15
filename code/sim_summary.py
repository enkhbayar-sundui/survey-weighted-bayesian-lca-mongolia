# -*- coding: utf-8 -*-
"""Бүлэг 4: симуляцийн үр дүнг нэгтгэх (Хүснэгт 4.2, Зураг 4.1)."""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import B
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.spines.top": False, "axes.spines.right": False})
rows = []
for s in ("S1", "S2", "S3", "S4"):
    f = B + f"sim/{s}.json"
    if os.path.exists(f):
        rows += json.load(open(f))
df = pd.DataFrame(rows)
# S4-ийн 60-р давталтад SWOLCA-ийн сэмплер холилдоогүй (шошгоны солигдол) тул бүх аргаас хасав
df = df[~((df.scen == "S4") & (df.rep == 60))]
ML = {"SWOLCA_noadj": "Псевдо-постериор (засваргүй)", "SWOLCA": "Псевдо-постериор + засвар (SWOLCA)"}
MO = list(ML)
agg = df.groupby(["scen", "model", "par"]).agg(bias=("bias", "mean"), width=("width", "mean"),
                                               cover=("cover", "mean"), nrep=("rep", "nunique")).reset_index()
agg.to_csv(B + "tab/T4_2_sim.csv", index=False)
nrep = df.groupby("scen").rep.nunique().to_dict()
json.dump(nrep, open(B + "tab/T4_nrep.json", "w"))
print(nrep)
print(agg.pivot_table(index=["scen", "model"], columns="par", values=["bias", "width", "cover"]).round(3).to_string())

# Зураг 4.1: хамралт (дээд эгнээ) ба дундаж үнэмлэхүй хазайлт (доод эгнээ)
cols = {"SOLCA": "#8a8984", "SWOLCA_noadj": "#eb6834", "SWOLCA": "#2a78d6", "WOLCA": "#1e9e6a"}
mk = {"SOLCA": "o", "SWOLCA_noadj": "s", "SWOLCA": "D", "WOLCA": "^"}
PL = {"pi": "π (ангийн эзлэх хувь)", "theta": "θ (ангийн профайл)", "xi": "β (probit коэффициент)"}
sc = [s for s in ("S1", "S2", "S3", "S4") if s in nrep]
fig, ax = plt.subplots(2, 3, figsize=(9.2, 5.4))
for j, par in enumerate(("pi", "theta", "xi")):
    for m_i, m in enumerate(MO):
        a = agg[(agg.model == m) & (agg.par == par)].set_index("scen").reindex(sc)
        x = np.arange(len(sc)) + (m_i - 0.5) * 0.18
        ax[0, j].plot(x, a.cover, mk[m], color=cols[m], ms=6, label=ML[m])
        ax[1, j].plot(x, a.bias, mk[m], color=cols[m], ms=6)
    ax[0, j].axhline(0.95, color="#52514e", lw=0.8, ls="--")
    ax[0, j].set_ylim(0.7, 1.0); ax[0, j].set_title(PL[par], fontsize=9)
    for i in (0, 1):
        ax[i, j].set_xticks(range(len(sc))); ax[i, j].set_xticklabels(sc)
        ax[i, j].grid(axis="y", color="#e6e5e0", lw=0.6)
    ax[1, j].set_ylim(bottom=0)
ax[0, 0].set_ylabel("95%-ийн интервалын хамралт"); ax[1, 0].set_ylabel("Дундаж үнэмлэхүй хазайлт")
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(B + "fig/F4_1_sim.png", dpi=200)
