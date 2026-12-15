# -*- coding: utf-8 -*-
"""Хүнсний талон авдаг өрхийн хувийн (анги бүрээр) завсарт загварын параметрийн
тодорхойгүй байдлыг нэмж тооцох мэдрэмжийн шалгалт (Диплом 2.8, 35-р засвар).

1) SWOLCA 2024-ийн тогтмол шатыг дипломын тохиргоогоор давтан ажиллуулна
   (K = 6, α = 1, 6000 давталт, эхний 3000-г хасаж, 3 тутамд хадгална, seed = 12),
   Williams–Savitsky-ийн засвар хийнэ.
2) Одоогийн арга: p̂ᵢₖ-г постериор дундаж π, θ-аар тооцож, харьцааны үнэлэгч R̂ₖ ба
   түүний дизайнд суурилсан стандарт алдаа (Тейлорын шугамчлал).
3) Засварласан 200 постериор дээж бүрт p̂ᵢₖ, R̂ₖ-г дахин тооцож, нийт дисперс =
   дизайны дисперсийн дундаж + (1 + 1/M) · дээж хоорондын дисперс.

Ажиллуулах: python code/talon_sensitivity.py
Шаардлага: numpy, pandas, scipy, numba, jax (blca.py-ийн шаардлага).
Үр дүн (2026-12-03): цэгэн үнэлэлт ≤ 0.03 пункт өөрчлөгдөж, завсар 1.04–1.24 дахин өргөссөн.
"""
import os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blca
from real_cov import covariates
from scipy.special import ndtr

DATA = os.path.join(HERE, "..", "data", "hh_2024.csv")
d4 = pd.read_csv(DATA)
G = [c for c in d4.columns if c.endswith("_cat")]
X = d4[G].values.astype(np.int64)
w, st, ps = d4.hhweight.values, d4.strata.values, d4.psu.values
y = d4.cvd_any_adult.values.astype(int)
V = covariates(d4).values
fs = d4.food_stamp.fillna(0).values.astype(float)

# 1) тогтмол шат ба засвар
t = time.time()
f = blca.fit_lca(X, w=w, y=y, V=V, K=6, alpha=1.0, n_iter=6000, burn=3000, thin=3, seed=12)
f = blca.order_by_size(blca.relabel(f))
f = blca.variance_adjust(f, "sup", X, w, st, ps, y=y, V=V)
K = f["K"]
print(f"Тооцоо {time.time() - t:.0f} с; π (%):", np.round(f["pi"].mean(0) * 100, 1), "| засвар:", f["adj_info"])

# шалгалт: стандартчилсан ЗСӨ магадлал (Хүснэгт 4.4-тэй тулгах)
wn = w / w.sum(); ba, ga = f["beta_adj"], f["gamma_adj"]
sel = np.linspace(0, len(ba) - 1, 400).astype(int)
pr = np.array([[np.sum(wn * ndtr(ba[s, k] + V @ ga[s])) for k in range(K)] for s in sel])
print("Стандартчилсан ЗСӨ магадлал (%):", np.round(pr.mean(0) * 100, 1))

def soft(theta, pi):
    """Зөвхөн хүнсний мэдээллээр ангид хамаарах магадлал p̂ᵢₖ."""
    lp = np.log(pi)[None, :] + sum(np.log(theta[j][:, X[:, j]]).T for j in range(X.shape[1]))
    lp -= lp.max(1, keepdims=True); p = np.exp(lp)
    return p / p.sum(1, keepdims=True)

# 2) одоогийн арга
P0 = soft(f["theta"].mean(0), f["pi"].mean(0))
cur = np.array([blca.design_ratio(fs * P0[:, k], P0[:, k], w, st, ps) for k in range(K)])

# 3) засварласан дээж бүрт
idx = np.linspace(0, len(f["pi_adj"]) - 1, 200).astype(int)
R = np.zeros((len(idx), K)); S2 = np.zeros((len(idx), K))
for a, m in enumerate(idx):
    P = soft(f["theta_adj"][m], f["pi_adj"][m])
    for k in range(K):
        r, se = blca.design_ratio(fs * P[:, k], P[:, k], w, st, ps)
        R[a, k] = r; S2[a, k] = se ** 2
M = len(idx); T = S2.mean(0) + (1 + 1 / M) * R.var(0, ddof=1)

print("\nАнги | одоогийн %, 95% завсар | параметрийн тодорхойгүй байдалтай %, 95% завсар | өргөсөлт")
rows = []
for k in range(K):
    m0, s0 = cur[k]; m1, s1 = R[:, k].mean(), np.sqrt(T[k])
    rows.append(dict(class_=f"А{k+1}", cur=100 * m0, cur_lo=100 * max(m0 - 1.96 * s0, 0), cur_hi=100 * (m0 + 1.96 * s0),
                     new=100 * m1, new_lo=100 * max(m1 - 1.96 * s1, 0), new_hi=100 * (m1 + 1.96 * s1), width_ratio=s1 / s0))
    r_ = rows[-1]
    print(f"А{k+1} | {r_['cur']:.2f} ({r_['cur_lo']:.2f}–{r_['cur_hi']:.2f}) | {r_['new']:.2f} ({r_['new_lo']:.2f}–{r_['new_hi']:.2f}) | ×{r_['width_ratio']:.2f}")
pd.DataFrame(rows).round(3).to_csv(os.path.join(HERE, "..", "tab", "talon_sensitivity.csv"), index=False, encoding="utf-8-sig")
