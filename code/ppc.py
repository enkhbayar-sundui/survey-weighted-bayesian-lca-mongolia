# -*- coding: utf-8 -*-
"""Загварын тохирлын шалгалт (SWOLCA 2024): загварт суурилсан маргинал ба хос хэрэглээний магадлалыг
дизайнд суурилсан ажиглагдсан үнэлэлттэй харьцуулах."""
import os
import sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blca
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import B
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.spines.top": False, "axes.spines.right": False})
d = pd.read_csv(B + "data/hh_2024.csv"); G = [c for c in d.columns if c.endswith("_cat")]
X = d[G].values; w = d.hhweight.values; st = d.strata.values; ps = d.psu.values
sw = pickle.load(open(B + "out/swolca2024.pkl", "rb"))
pi, th = sw["pi_adj"], sw["theta_adj"]            # S×K, S×J×K×R
sel = np.linspace(0, len(pi) - 1, 400).astype(int)
J, R = X.shape[1], th.shape[-1]
# маргинал P(x_j = r)
mod = np.einsum("sk,sjkr->sjr", pi[sel], th[sel])  # S×J×R
res = dict()
rows = []
for j in range(J):
    for r in range(R):
        m, se = blca.design_mean((X[:, j] == r).astype(float), w, st, ps)
        q = mod[:, j, r]
        rows.append(dict(j=j, r=r, obs=m, lo=m - 1.96 * se, hi=m + 1.96 * se, mod=q.mean(), mlo=np.quantile(q, .025), mhi=np.quantile(q, .975)))
mg = pd.DataFrame(rows)
mg["in_ci"] = (mg["mod"] >= mg["lo"]) & (mg["mod"] <= mg["hi"])
mg["overlap"] = (mg["mhi"] >= mg["lo"]) & (mg["mlo"] <= mg["hi"])
res["marg_n"] = len(mg); res["marg_in_ci"] = float(mg.in_ci.mean()); res["marg_overlap"] = float(mg.overlap.mean())
res["marg_maxabs"] = float((mg["mod"] - mg.obs).abs().max()); res["marg_meanabs"] = float((mg["mod"] - mg.obs).abs().mean())
# хос хэрэглээ P(x_j>0, x_l>0)
U = (X > 0).astype(float); wn = w / w.sum()
obs_pair = (U * wn[:, None]).T @ U
pbar = pi[sel].mean(0); u = 1 - th[sel][:, :, :, 0].mean(0)    # J×K
mod_pair = (u * pbar[None, :]) @ u.T
marg = obs_pair.diagonal()
ind_pair = np.outer(marg, marg)
iu = np.triu_indices(J, 1)
e_lca = np.abs(mod_pair[iu] - obs_pair[iu]); e_ind = np.abs(ind_pair[iu] - obs_pair[iu])
res.update(pair_n=int(len(iu[0])), pair_meanabs_lca=float(e_lca.mean()), pair_meanabs_ind=float(e_ind.mean()),
           pair_maxabs_lca=float(e_lca.max()), pair_maxabs_ind=float(e_ind.max()),
           pair_within2_lca=float((e_lca < 0.02).mean()), pair_within2_ind=float((e_ind < 0.02).mean()))
json.dump(res, open(B + "out/ppc.json", "w"), indent=1)
print(json.dumps(res, indent=1))
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.8))
ax[0].plot([0, 1], [0, 1], color="#8a8984", lw=0.8, ls="--")
ax[0].errorbar(mg.obs, mg["mod"], xerr=1.96 * (mg.hi - mg.obs) / 1.96, fmt="o", ms=3, color="#2a78d6", ecolor="#b7d3f2", elinewidth=1, mec="white", mew=0.4)
ax[0].set_xlabel("Ажиглагдсан (жинлэсэн) хувь"); ax[0].set_ylabel("Загварт суурилсан магадлал")
ax[0].set_title("Хүнсний бүлэг × түвшин (116 нүд)", fontsize=8.5)
ax[1].plot([0, 1], [0, 1], color="#8a8984", lw=0.8, ls="--")
ax[1].plot(obs_pair[iu], ind_pair[iu], "o", ms=2.5, color="#eb6834", alpha=0.6, label="Бие даасан байдлын таамаглал")
ax[1].plot(obs_pair[iu], mod_pair[iu], "o", ms=2.5, color="#2a78d6", alpha=0.8, label="SWOLCA (6 анги)")
ax[1].set_xlabel("Ажиглагдсан хос хэрэглээний хувь"); ax[1].set_title("Хүнсний бүлгийн хос (406 хос)", fontsize=8.5)
ax[1].legend(frameon=False, fontsize=7.5, loc="upper left")
for a in ax: a.grid(color="#e6e5e0", lw=0.6)
fig.tight_layout(); fig.savefig(B + "fig/F5_7_ppc.png", dpi=220)
